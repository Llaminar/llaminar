/**
 * @file ModelKLDCanary.cpp
 * @brief Observe full-vocabulary production logits on an identical forced trajectory.
 *
 * RuntimeInitPhase owns model admission, MPI and captured execution. Explicit
 * diagnostic host-logit publication is enabled at request boundaries; its
 * timings are never used as canonical throughput. The forced-token result owns
 * whether a row was committed, preventing a guessed or double-forwarded token.
 * Legacy diagnostics accept one CUDA or ROCm device. The versioned QFN request
 * additionally authenticates supported CPU, CPU-tail and LocalTP runner owners.
 * Both use the production host-logit consumer without arithmetic interposition.
 * A DeepSeek-V4 frozen-history descriptor (llaminar.deepseek4-frozen-history.v1)
 * selects a diagnostic paired-panel observer: one local rank, MTP off, prefix
 * cache disabled, a fresh output directory and a byte-equal reset replay of
 * every authored history. The first case keeps its legacy replay position and
 * record; per-history reset records are published for the panel's consumption
 * (missing or corrupt rows are rejected when the evidence is used). It shares
 * the forced-trajectory row observer with QFN and
 * leaves the QFN request, its phases and its failure publication unchanged.
 * A chunk-invariance descriptor (llaminar.deepseek4-chunk-invariance.v1)
 * encodes one >4096-token frozen prompt with the production tokenizer, records
 * one full-vocabulary bank through the same row observer and verifies the
 * actual submitted prefill replay geometry (device-owned (width, live) chunk
 * words) against the production retained-family planner. Nothing runs it by
 * default and it grants no release eligibility.
 * Dynamic CPU joint request reset compares a distinct late baseline and replay under one
 * original checked placement scope; Static retains its early/late byte oracle.
 * The ordinary numerical histories and actual movement remain unchanged.
 * Frozen workload and artifact paths are explicit tool arguments, independent
 * of a workspace mount. Both backends use the same observer and phase schedule.
 * A lexical entry owner retires native workers before vendor exit callbacks;
 * MPI shutdown closes that same owner before finalizing communicator state.
 */
#include "utils/MPISessionOwner.h"
#include "backends/GPUDeviceProcessLifetime.h"
#include "app/RuntimeInitPhase.h"
#include "app/MPIBootstrapPhase.h"
#include "ModelKLDQFNContract.h"
#include "ModelKLDQFNOwner.h"
#include "execution/runner/RankInitializationLifecycle.h"
#include "loaders/ModelContext.h"
#include "loaders/ModelLoader.h"
#include "planning/GraphSnapshotMemoryCapacity.h"
#include "loaders/PreparedWeightStore.h"
#include "loaders/ExpertGemmRegistry.h"
#include "execution/moe/ExpertShardSourceSelection.h"
#include "loaders/ResolvedImmutableRowTablePlacement.h"
#include "planning/ModelMemoryProfile.h"
#include "execution/moe/MoEOverlayCapacityResolver.h"
#include "execution/moe/MoEPipelinePreparedPlan.h"
#include "execution/local_execution/graph/IGraphExecutor.h"
#include "execution/local_execution/engine/PrefillBucketUtils.h"
#include "utils/PrefillGraphBucketDefaults.h"
#include "utils/Sha256.h"
#include <array>
#include <charconv>
#include <cctype>
#include <functional>
#include <map>
#include <set>
#include <span>
#include "utils/MPIBootstrap.h"
#include "utils/PerfStatsCollector.h"
#include "utils/DebugEnv.h"
#include "config/OrchestrationConfigParser.h"
#include "execution/runner/IOrchestrationRunner.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <optional>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>
#include "models/ModelCapabilities.h"

using namespace llaminar2;
using json = nlohmann::json;

/** @brief Publish one complete report only after its output streams are closed. */
void publish(const std::filesystem::path &path, const json &value)
{
    std::ofstream output(path);
    output << value.dump(2) << '\n';
    if (!output) throw std::runtime_error("Cannot write accuracy report");
}

/**
 * @brief Save one fresh finite full-vocabulary row at its existing joined result boundary.
 * @param runner Original production runner owning the published logits.
 * @param output Caller-owned original history file stream.
 * @param position Exact consumed-token position of the original observation.
 * @param phase_begin Optional diagnostic host phase start, never a device timing event.
 * @return Existing row metadata and, when requested, elapsed host nanoseconds through
 * the original logits join. Validation, JSON construction and file I/O are excluded.
 * @throws std::runtime_error If the original result or output is incomplete.
 */
json saveLogits(IOrchestrationRunner &runner, std::ofstream &output, size_t position,
               std::optional<std::chrono::steady_clock::time_point> phase_begin = std::nullopt)
{
    /*
     * lastLogits() authenticates the current device publication, queues the
     * exact producer-event wait on the explicit host bridge, and returns only
     * after the full vocabulary D2H completes. Accuracy has no timing interval
     * to close. An extra benchmark rendezvous incorrectly applies a collective
     * deadline to all already-submitted prefill buckets on a single GPU.
     * Missing publications and transfer failures remain fatal in the native
     * consuming API. The passive lifetime observer records health throughout.
     */
    const float *logits = runner.lastLogits();
    const auto joined = std::chrono::steady_clock::now();
    const int vocabulary = runner.vocabSize();
    if (!logits || vocabulary <= 0)
        throw std::runtime_error("No complete host logits at the diagnostic result boundary");
    if (!std::all_of(logits, logits+vocabulary, [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("Nonfinite next-token logits");
    output.write(reinterpret_cast<const char *>(logits), vocabulary*sizeof(float));
    if (!output) throw std::runtime_error("Could not persist full-vocabulary row");
    json row={{"consumed_tokens",position}, {"argmax",std::max_element(logits,logits+vocabulary)-logits},
              {"vocabulary",vocabulary}};
    if (phase_begin)
        row["diagnostic_host_phase_ns"] = std::chrono::duration_cast<std::chrono::nanoseconds>(joined-*phase_begin).count();
    return row;
}

/**
 * @brief Observe only real prepared/PMA/source owners after original RuntimeInit.
 * @param request Checked frozen diagnostic request, never an allocation authority.
 * @param runner Actual ready production runner; no test factory or owner mirror.
 * @param original_owner Sole exported contract retained by the complete observer lifetime.
 * @return Passive exact source/config/plan descriptors for the result artifact.
 * @throws std::invalid_argument For changed source, unsupported topology or missing owner proof.
 */
json authenticateQFN(const accuracy::QFNObserverRequest &request, IOrchestrationRunner &runner,
                     const ModelContextReuseContract &original_owner, bool joint_follower = false,
                     const OrchestrationConfig *original_request_config = nullptr)
{
    using accuracy::requireQFN;
    const auto *owner = &original_owner;
    requireQFN(owner->context && owner->reuse_authority && owner->physical_memory_authority,
               "QFN observer needs the actual admitted model/prepared/PMA owner");
    auto &model = *owner->context;
    const auto profile = ModelMemoryProfile::fromLoader(model.concreteLoader());
    accuracy::requireQFNSourceGeometry({.runner_architecture=runner.architecture(),
        .model_architecture=model.architecture(),.main_layers=profile.n_layers,
        .source_vocabulary=profile.vocab_size,.experts=profile.expert_count,
        .runner_vocabulary=runner.vocabSize()},runner.config(),runner.executionPlan(),joint_follower);
    requireQFN(!joint_follower || bool(owner->prepared_routed_weight_plan),
               "QFN follower lacks original prepared source placement");
    const OrchestrationConfig *surface_config =
        original_request_config ? original_request_config : &runner.config();
    auto surface = joint_follower
        ? accuracy::qfnCPUJointFollowerSurface(runner.config(),runner.executionPlan(),
            owner->prepared_weight_plan,*owner->prepared_routed_weight_plan)
        : accuracy::qfnObservationSurface(runner.executionPlan(),surface_config);
    const auto &expected = request.corpus().at("source");
    requireQFN(model.path() == runner.config().model_path, "QFN original model path differs from actual parsed configuration");
    const auto paths = model.artifactPaths();
    json descriptors=expected.at("shards");
    if (runner.config().shared_predictor)
    {
        requireQFN(model.concreteLoader().ggufPredictorDirectory() &&
                   model.concreteLoader().predictorManifest() &&
                   model.concreteLoader().predictorMaterialization()==accuracy::qfnPredictorMaterialization(runner.config().mtp),
                   "QFN paired predictor materialization differs from original retained graph capacity");
        descriptors.push_back(expected.at("shared_predictor"));
    }
    requireQFN(paths.size() == descriptors.size(), "QFN source shard inventory changed");
    json source = json::array();
    for (std::size_t i = 0; i < paths.size(); ++i)
    {
        const auto &descriptor = descriptors.at(i);
        source.push_back(accuracy::qfnRequireOriginalSourceStat(descriptor, paths[i]));
    }
    requireQFN(request.topology().at("arithmetic").at("gdn_projection") == gdnProjectionArithmeticName(debugEnv().gemm.gdn_projection_arithmetic) &&
               request.topology().at("arithmetic").at("moe_router") == moeRouterArithmeticName(resolveMoERouterArithmetic(
                   debugEnv().gemm.moe_router_arithmetic, runner.architecture())),
               "QFN observer actual source/default arithmetic policy differs");
    const auto &gemm = debugEnv().gemm;
    const json actual_residual = {{"hc_up", quantizedActivationOperandPrecisionName(gemm.qfn_hc_up_activation)},
        {"gdn_output", quantizedActivationOperandPrecisionName(gemm.qfn_gdn_output_activation)},
        {"fa_output", quantizedActivationOperandPrecisionName(gemm.qfn_fa_output_activation)},
        {"gdn_qkv", quantizedActivationOperandPrecisionName(gemm.qfn_gdn_qkv_activation)}};
    for (const auto &[key, value] : actual_residual.items())
        requireQFN(request.topology().at("arithmetic").at(key) == value, "QFN inherited correction selector differs");
    if(!joint_follower) {
        const auto placement = model.resolvedImmutableRowTablePlacement();
        if (surface == accuracy::QFNObservationSurface::AutoGPUPipeline)
        {
            // Only the embedding/first pipeline stage materializes PLE rows;
            // downstream stages hold no PLE table. Validate whenever present.
            if (!runner.executionPlan().prev_rank.has_value())
                requireQFN(bool(placement), "QFN auto GPU pipeline stage 0 original PLE placement is missing");
            if (placement)
                placement->requireRequestedPolicy(runner.config().ngram_table_policy);
        }
        else
        {
            requireQFN(bool(placement), "QFN observer original PLE placement is missing");
            placement->requireRequestedPolicy(runner.config().ngram_table_policy);
        }
    } else requireQFN(accuracy::qfnDistributedCPUJointIntent(runner.config()) && surface==accuracy::QFNObservationSurface::CPUExpertFollower,
                      "QFN follower source authentication requires original distributed CPU joint intent");
    if (joint_follower)
    {
        // The fragment address comes from original prepared placement, never
        // the rank scheduler primary (which can carry a different NUMA label).
        const auto weights=model.concreteWeightManager();
        const auto store=weights?weights->preparedWeightStoreIfInitialized():nullptr;
        requireQFN(weights && store && store->physicalMemoryAuthority().get()==owner->physical_memory_authority.get() &&
            owner->prepared_routed_weight_plan && !owner->pipeline_prepared_plan,
            "QFN follower lacks original source/store/PMA/placement authority");
        const auto& prepared=*owner->prepared_routed_weight_plan;
        requireQFN(MoEExpertOwnerMap::usesCPUJointFragments(prepared) && prepared.first_model_layer==0 &&
            prepared.placements.size()==size_t(profile.n_layers),
            "QFN follower original fragment layer coverage differs");
        const auto participants=MoEExpertOwnerMap::declaredParticipants(prepared,{.reject_tensor_sharded_domains=false});
        size_t local_members=0;
        for(const auto& participant:participants) {
            if(participant.world_rank!=runner.executionPlan().rank || !participant.address.isCPU())continue;
            const auto domain=std::find_if(prepared.domains.begin(),prepared.domains.end(),[&](const auto& value){return value.name==participant.domain_name;});
            requireQFN(domain!=prepared.domains.end() && domain->routed_compute_policy==RoutedExpertComputePolicy::TensorSharded &&
                domain->participants.size()>1,"QFN follower original CPU member is not joint");
            const std::string identity="rank="+std::to_string(participant.world_rank)+" domain="+participant.domain_name+
                " member="+std::to_string(participant.domain_participant_index)+" fragment_numa="+std::to_string(participant.address.numa_node)+
                " primary_numa="+std::to_string(runner.executionPlan().primary_device.numa_node);
            const auto fail=[&](bool valid,const char* message){if(!valid)throw std::invalid_argument(std::string(message)+"; "+identity);};
            fail(participant.world_rank_known && participant.address.device_ordinal==0 && participant.address.numa_node>=0 &&
                accuracy::qfnAddressOwnedByRank(runner.executionPlan(),participant.address),"QFN follower original fragment endpoint differs");
            for(const auto& layer:prepared.placements) {
                const auto lease=weights->expertGemmRegistry().acquireJointLayer(store->modelId(),participant,layer.layer);
                fail(lease && lease->joint_source,"QFN follower original prepared fragment lease missing");
                const auto& source=*lease->joint_source;
                fail(source.participant()==participant && source.layer()==layer.layer && source.cohort() &&
                    source.ownership().geometry().experts==profile.expert_count,"QFN follower prepared source/cohort differs");
                std::vector<int> expected;
                for(size_t expert=0;expert<layer.routed_expert_tier.size();++expert)
                    if(layer.routed_expert_tier[expert]==participant.tier_idx)expected.push_back(static_cast<int>(expert));
                fail(std::vector<int>(source.expertIds().begin(),source.expertIds().end())==expected &&
                    lease->experts.size()==layer.routed_expert_tier.size() && lease->sources.size()==expected.size()*3,
                    "QFN follower original selected expert coverage differs");
            }
            ++local_members;
        }
        requireQFN(local_members>0,"QFN follower has no original local prepared CPU joint member");
    }
    else if (surface == accuracy::QFNObservationSurface::CPU)
    {
        // The ordinary CPU main cell has no ExpertOverlay authority. Its real
        // reuse contract already authenticates complete graph preparation and
        // the same PMA; require its actual CPU store instead of inventing one.
        const auto weights = model.concreteWeightManager();
        const auto store = weights ? weights->preparedWeightStoreIfInitialized() : nullptr;
        requireQFN(weights && store && store->physicalMemoryAuthority().get() == owner->physical_memory_authority.get() &&
                   weights->preparedRecordCountForDevice(runner.executionPlan().primary_device.toLocalDeviceId()) > 0 &&
                   !owner->pipeline_prepared_plan,
                   "QFN observer lacks its actual ordinary CPU prepared/store/PMA owner");
    }
    else if (surface == accuracy::QFNObservationSurface::AutoGPUPipeline)
    {
        const auto weights = model.concreteWeightManager();
        const auto store = weights ? weights->preparedWeightStoreIfInitialized() : nullptr;
        requireQFN(weights && store && store->physicalMemoryAuthority().get() == owner->physical_memory_authority.get(),
                   "QFN auto GPU pipeline lacks its actual prepared/store/PMA owner");
        if (owner->pipeline_prepared_plan)
        {
            requireQFN(owner->pipeline_prepared_plan->admission() &&
                       owner->pipeline_prepared_plan->admission()->physicalAdmission() &&
                       owner->pipeline_prepared_plan->admission()->physicalAdmission().get() ==
                           owner->physical_memory_authority->admission().get() &&
                       !owner->pipeline_prepared_plan->stages().empty(),
                       "QFN auto GPU pipeline lacks original per-stage prepared/source admission");
            for (const auto &stage : owner->pipeline_prepared_plan->stages())
                requireQFN(stage.placement && stage.placement->enabled && !stage.placement->placements.empty() &&
                           stage.metadata.num_layers > 0 && stage.metadata.num_experts == 512 &&
                           validateMoERoutedExpertPlacementPlan(*stage.placement,
                               {.layer_count=stage.metadata.num_layers, .routed_expert_count=512}).ok(),
                           "QFN auto GPU pipeline has incomplete original expert coverage");
        }
        const auto &plan = runner.executionPlan();
        if (plan.usesLocalTP())
        {
            for (const auto &address : plan.local_tp_devices)
                requireQFN(weights->preparedRecordCountForDevice(address.toLocalDeviceId()) > 0,
                           "QFN auto GPU pipeline participant lacks prepared GPU weight records");
        }
        else
        {
            requireQFN(weights->preparedRecordCountForDevice(plan.primary_device.toLocalDeviceId()) > 0,
                       "QFN auto GPU pipeline singleton lacks prepared GPU weight records");
        }
    }
    else if (surface == accuracy::QFNObservationSurface::CPUTailPipeline ||
             surface == accuracy::QFNObservationSurface::FixedNativePipeline ||
             surface == accuracy::QFNObservationSurface::HomogeneousLocalPP)
    {
        requireQFN(owner->pipeline_prepared_plan && owner->pipeline_prepared_plan->admission() &&
                   owner->pipeline_prepared_plan->admission()->physicalAdmission() &&
                   owner->pipeline_prepared_plan->stages().size() == runner.executionPlan().local_pp_devices.size(),
                   "QFN observer lacks original per-stage prepared/source admission");
        for (const auto &stage : owner->pipeline_prepared_plan->stages())
            requireQFN(stage.placement && stage.placement->enabled && !stage.placement->placements.empty() &&
                       stage.metadata.num_layers > 0 && stage.metadata.num_experts == 512 &&
                       validateMoERoutedExpertPlacementPlan(*stage.placement,
                           {.layer_count=stage.metadata.num_layers, .routed_expert_count=512}).ok(),
                       "QFN observer pipeline has incomplete original expert coverage");
    }
    else
    {
        requireQFN(owner->prepared_routed_weight_plan && owner->prepared_routed_weight_plan->enabled &&
                   !owner->prepared_routed_weight_plan->placements.empty() &&
                   owner->prepared_routed_weight_plan->first_model_layer == 0 && owner->expert_overlay_memory_admission &&
                   owner->expert_overlay_memory_admission->physical_memory_admission &&
                   !owner->routed_weight_authority_identity.empty() &&
                   owner->expert_overlay_memory_admission->layer_footprints.size() >= 48 &&
                   validateMoERoutedExpertPlacementPlan(*owner->prepared_routed_weight_plan,
                       {.layer_count=static_cast<int>(owner->expert_overlay_memory_admission->layer_footprints.size()),
                        .routed_expert_count=512}).ok(),
                   "QFN observer lacks complete original expert/prepared/admission authority");
        if (surface == accuracy::QFNObservationSurface::GPUCPUOverlay)
        {
            bool cpu = false;
            for (const auto &domain : owner->prepared_routed_weight_plan->domains)
                for (const auto &address : domain.participants) cpu |= address.device_type == DeviceType::CPU;
            requireQFN(cpu, "QFN observer single-GPU arm requires its original CPU expert capacity domain");
        }
        if (surface == accuracy::QFNObservationSurface::HomogeneousLocalTP)
            surface=accuracy::qfnPreparedLocalTPSurface(runner.executionPlan(),*owner->prepared_routed_weight_plan,surface_config);
    }
    std::vector<std::filesystem::path> artifacts(paths.begin(),paths.end());
    const auto source_identity=sha256FileSetIdentityHex(artifacts);
    requireQFN(bool(source_identity), "QFN source metadata identity is incomplete");
    return {{"source_file_set_identity",*source_identity}, {"surface", int(surface)},
            {"source_artifacts", source}, {"model_architecture", profile.architecture},
            {"main_layers", profile.n_layers}, {"vocabulary", profile.vocab_size}, {"experts", profile.expert_count},
            {"actual_config", json::parse(serializeOrchestrationConfig(runner.config()))},
            {"actual_rank_plan", runner.executionPlan().toString()},
            {"prepared_rank_plan", owner->prepared_weight_plan.toString()},
            {"routed_weight_authority_identity", owner->routed_weight_authority_identity},
            {"original_pma_owner", true},
            {"commit_contract", "actual Pending results; final successor is publication only"}};
}


/**
 * @brief Produce shared corpus-v2 coordinates after a successful public observation.
 * @param history Original immutable prompt and Pending teacher sequence.
 * @param offset Negative for prefill, otherwise the consumed teacher's zero-based offset.
 * @param vocabulary Actual admitted model vocabulary.
 * @return Metadata only; no row or numerical success is fabricated by this projection.
 */
json frozenLogitRow(const json &history, int offset, int vocabulary)
{
    const auto id = history.at("id").get<std::string>();
    return {{"history_id", id}, {"context_group", history.at("context_group")},
        {"row_id", id + (offset < 0 ? ":prefill" : ":decode:"+std::to_string(offset))},
        {"phase", offset < 0 ? "prefill" : "decode"},
        {"decode_offset", offset < 0 ? json(nullptr) : json(offset)},
        {"consumed_tokens", history.at("prompt_ids").size() + (offset < 0 ? 0u : std::size_t(offset+1))},
        {"input_token", offset < 0 ? json(nullptr) : history.at("continuation_ids").at(std::size_t(offset))},
        {"vocabulary", vocabulary}};
}

/** @brief Parse a positive row count tag, rejecting malformed diagnostic text. */
int positivePrefillRows(const std::string &text)
{
    int rows = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), rows);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || rows <= 0)
        throw std::runtime_error("Malformed prefill row count: " + text);
    return rows;
}

/**
 * @brief Verify observed prefill replay geometry against the production retained-family planner.
 * @param records Passive forward_graph records from the actual observation.
 * @param prompt_len Original prompt length in actual token IDs.
 * @param requested_max Explicit requested chunk cap from the authored policy.
 * @param primary_device Exact continuation device expected to own the replay.
 * @param history_id Frozen history identity for receipt coordinates.
 * @return Verified per-chunk geometry and the actual admitted ladder (honest limit).
 * @throws std::invalid_argument For missing, extra, changed or non-native replay evidence.
 */
json verifyChunkGeometry(const std::vector<PerfStatRecord> &records, int prompt_len, int requested_max,
                         const std::string &primary_device, const std::string &history_id)
{
    using accuracy::requireQFN;
    constexpr std::size_t words_per_chunk = 3;
    const auto is_gpu = [](const std::string &device) {
        return device.starts_with("CUDA:") || device.starts_with("ROCm:");
    };
    std::set<int> widths;
    std::map<std::string, std::vector<const PerfStatRecord *>> replays, captures;
    for (const auto &record : records)
    {
        if (record.domain != "forward_graph" || record.name != "prefill_graph_phase" ||
            record.phase != "prefill" || !is_gpu(record.device))
            continue;
        const auto phase = record.tags.find("capture_phase");
        const auto width = record.tags.find("bucket_seq_len");
        if (phase == record.tags.end() || width == record.tags.end())
            continue;
        const int bucket = positivePrefillRows(width->second);
        if (phase->second == "replay")
        {
            widths.insert(bucket);
            replays[record.device].push_back(&record);
        }
        else
        {
            captures[record.device].push_back(&record);
        }
    }
    requireQFN(!widths.empty(), "Chunk invariance lost its native continuation chunk evidence");
    requireQFN(replays.contains(primary_device),
               "Chunk invariance primary continuation did not replay native prefill");
    const std::vector<int> ladder(widths.begin(), widths.end());
    const auto policy = PrefillChunkSchedulerPolicy::forRetainedBucketFamily(ladder, 0, prompt_len);
    const auto schedule = planPrefillChunkSchedule(policy);
    requireQFN(schedule.ok, ("Chunk invariance cannot plan the observed ladder: " +
                             schedule.error).c_str());
    // Group expected words by the production (width, live) pair: a padded tail
    // reuses the same captured bucket with fewer live rows, so each record is
    // keyed by both and slices the same by-width word list in replay order.
    using WidthLive = std::pair<int, int>;
    std::map<WidthLive, std::vector<std::uint64_t>> by_width_live;
    for (const auto &chunk : schedule.chunks)
    {
        auto &words = by_width_live[{chunk.bucket_seq_len, chunk.real_count}];
        words.insert(words.end(), {static_cast<std::uint64_t>(chunk.chunk_index),
            static_cast<std::uint64_t>(chunk.token_offset),
            static_cast<std::uint64_t>(chunk.token_offset + chunk.real_count)});
    }
    json devices = json::array();
    for (const auto &[device, device_replays] : replays)
    {
        std::set<int> seen;
        for (const auto *record : device_replays)
        {
            const auto live = record->tags.find("real_token_count");
            const auto width = record->tags.find("bucket_seq_len");
            requireQFN(record->kind == PerfStatRecord::Kind::Counter && record->count > 0 &&
                       record->value == static_cast<double>(record->count) &&
                       live != record->tags.end() && width != record->tags.end() &&
                       record->sequence_minimum_words.size() == words_per_chunk,
                       "Chunk invariance replay changed its original native span schema");
            const int rows = positivePrefillRows(width->second);
            const int live_rows = positivePrefillRows(live->second);
            const auto expected = by_width_live.find({rows, live_rows});
            requireQFN(expected != by_width_live.end(),
                       "Chunk invariance replay emitted an unplanned (width, live) chunk");
            const auto &words = expected->second;
            const auto first_index = record->sequence_minimum_words.front();
            std::size_t offset = 0;
            while (offset < words.size() && words[offset] < first_index)
                offset += words_per_chunk;
            requireQFN(offset < words.size() && words[offset] == first_index &&
                       record->count <= (words.size() - offset) / words_per_chunk,
                       "Chunk invariance replay changed its original native chunk range");
            const auto span = std::span<const std::uint64_t>(words).subspan(
                offset, static_cast<std::size_t>(record->count) * words_per_chunk);
            requireQFN(PerfStatsCollector::matchesCounterSequence(*record, span, words_per_chunk),
                       "Chunk invariance replay changed its original live chunk order or offsets");
            for (std::size_t step = 0; step < span.size(); step += words_per_chunk)
                requireQFN(seen.insert(static_cast<int>(span[step])).second,
                           "Chunk invariance replay repeated an original native chunk");
        }
        requireQFN(seen.size() == schedule.chunks.size(),
                   "Chunk invariance is missing an original participant's chunk replay");
        devices.push_back(device);
    }
    // Every replayed width must have its own captured native graph. Warmup may
    // additionally capture other admitted widths; those are kept as evidence but
    // do not change the required per-width captures.
    std::map<int, std::size_t> captures_by_width;
    for (const auto &[device, device_captures] : captures)
    {
        (void)device;
        for (const auto *record : device_captures)
        {
            const auto width = record->tags.find("bucket_seq_len");
            requireQFN(width != record->tags.end() &&
                       record->kind == PerfStatRecord::Kind::Counter && record->count > 0,
                       "Chunk invariance capture lost its original bucket width");
            if (widths.contains(positivePrefillRows(width->second)))
                captures_by_width[positivePrefillRows(width->second)] += record->count;
        }
    }
    for (const int width : widths)
        requireQFN(captures_by_width[width] > 0,
                   ("Chunk invariance replay has no captured graph for bucket width " +
                       std::to_string(width)).c_str());
    json chunks = json::array();
    for (const auto &chunk : schedule.chunks)
        chunks.push_back({{"chunk_index", chunk.chunk_index}, {"token_offset", chunk.token_offset},
            {"logical_rows", chunk.real_count}, {"physical_rows", chunk.bucket_seq_len}});
    const int actual_max = ladder.back();
    return {{"schema", "llaminar.model-kld-chunk-geometry.v1"}, {"history_id", history_id},
        {"primary_device", primary_device}, {"requested_max_bucket", requested_max},
        {"actual_max_bucket", actual_max}, {"fully_admitted", actual_max == requested_max},
        {"ladder", ladder}, {"logical_rows", prompt_len}, {"chunks", std::move(chunks)},
        {"native_devices", std::move(devices)}, {"native_replay_required", true},
        {"native_replay_observed", true}, {"geometry_verified", true}};
}

/**
 * @brief Observe one frozen history with the same admitted production runner.
 * @param runner Original ready runner, never re-created between histories.
 * @param history Immutable prompt/teacher/reference control from the shared corpus.
 * @param output Exclusive fresh output directory owned by this invocation.
 * @return Closed full-vocabulary file and exact source-owned row metadata.
 * @throws std::runtime_error For failed publication, changed commit semantics or incomplete output.
 */
json observeFrozenHistory(IOrchestrationRunner &runner, const json &history, const std::filesystem::path &output,
    bool observeQFN = false,
    std::function<void(IOrchestrationRunner &, json &)> after_prefill = {})
{
    const auto prompt = history.at("prompt_ids").get<std::vector<int32_t>>();
    const auto continuation = history.at("continuation_ids").get<std::vector<int32_t>>();
    const auto name = history.at("id").get<std::string>();
    runner.clearCache();
    const auto path = std::filesystem::absolute(output/(name+".f32"));
    std::ofstream logits(path,std::ios::binary);
    json rows = json::array();
    const auto prefill_begin = std::chrono::steady_clock::now();
    {
        std::optional<accuracy::ScopedQFNObservationPhase> phase;
        if (observeQFN) phase.emplace(ExecutionPhase::PREFILL);
        if (!runner.prefill(prompt)) throw std::runtime_error("Frozen-history prefill failed: "+runner.lastError());
    }
    const auto prefill_observation=saveLogits(runner,logits,prompt.size(),prefill_begin);
    rows.push_back(frozenLogitRow(history,-1,runner.vocabSize()));
    json phase_timings=json::array({{{"row_id",rows.back().at("row_id")},{"phase","prefill"},
        {"original_input_tokens",prompt.size()},
        {"host_wall_ns",prefill_observation.at("diagnostic_host_phase_ns")}}});
    json boundary_rows = json::array();
    if (after_prefill)
    {
        // The snapshot map holds the last prefill publication. Capture the
        // declared boundary values here, before a forced decode forward can
        // replace the final-bucket values with one-row decode publications.
        after_prefill(runner, boundary_rows);
    }
    for (std::size_t i=0;i<continuation.size();++i)
    {
        const auto decode_begin = std::chrono::steady_clock::now();
        const auto forced = [&] {
            std::optional<accuracy::ScopedQFNObservationPhase> phase;
            if (observeQFN) phase.emplace(ExecutionPhase::DECODE);
            return runner.forceDecodeToken(continuation[i]);
        }();
        if (!forced.success() || forced.tokens.size()!=1 || forced.tokens[0]!=continuation[i] ||
            forced.returned_token_commit!=ReturnedTokenCommitState::Pending)
            throw std::runtime_error("Frozen-history Pending teacher transaction failed: "+forced.error);
        if (i>0)
        {
            const auto observation=saveLogits(runner,logits,prompt.size()+i,decode_begin);
            rows.push_back(frozenLogitRow(history,int(i-1),runner.vocabSize()));
            phase_timings.push_back({{"row_id",rows.back().at("row_id")},{"phase","decode"},
                {"original_input_tokens",1},{"host_wall_ns",observation.at("diagnostic_host_phase_ns")}});
        }
    }
    logits.close();
    if (!logits || rows.size()!=history.at("decode_rows").get<std::size_t>()+1 ||
        std::filesystem::file_size(path)!=rows.size()*std::size_t(runner.vocabSize())*sizeof(float))
        throw std::runtime_error("Frozen-history observation inventory/output is incomplete");
    // The first Pending teacher only stages a token; it is deliberately not
    // labeled as a completed decode. Every timed row uses the existing host
    // logits join, including its diagnostic D2H, without another native probe.
    json result_value = {{"history_id",name},{"logits_file",path.string()},{"rows",rows},
        {"diagnostic_phase_timings",{{"clock","steady_clock"},{"unit","nanoseconds"},
            {"scope","original_runner_call_through_existing_host_logits_join"},
            {"includes_diagnostic_full_vocabulary_d2h",true},
            {"includes_reset_validation_or_file_io",false},
            {"lookup_stall_timing",false},{"release_throughput_qualified",false},
            {"phases",std::move(phase_timings)}}}};
    if (after_prefill)
        result_value["boundary_snapshots"] = std::move(boundary_rows);
    return result_value;
}

/**
 * @brief Compare distinct closed reset banks with bounded CPU buffers.
 * @param a Original native observation file, after its stream is closed.
 * @param b Final independent replay file from the same admitted runner.
 * @return True only for separate files with identical original FP32 bytes.
 * @throws std::filesystem::filesystem_error For missing or inaccessible files.
 */
bool qfnResetBytesEqual(const std::filesystem::path &a, const std::filesystem::path &b)
{
    if (std::filesystem::equivalent(a,b) || std::filesystem::file_size(a)!=std::filesystem::file_size(b)) return false;
    std::ifstream first(a,std::ios::binary), second(b,std::ios::binary);
    std::array<char,65536> left{},right{};
    while (first)
    {
        first.read(left.data(),left.size()); second.read(right.data(),right.size());
        if (first.gcount()!=second.gcount() || !std::equal(left.begin(),left.begin()+first.gcount(),right.begin())) return false;
    }
    return first.eof() && second.eof();
}

/**
 * @brief Require actual phase/path records from every admitted GPU; CPU remains host graph execution.
 * @param runner Actual runner whose histories have completed, before shutdown.
 * @param observation Existing owner-authored physical shape and source evidence.
 * @return Original positive path records retained for external source/build/driver joins.
 * @throws std::runtime_error For absent, partial, eager or unsupported native phase evidence.
 */
json requireQFNPath(IOrchestrationRunner &runner, const json &observation,
                    const OrchestrationConfig *original_request_config = nullptr)
{
    const OrchestrationConfig *surface_config =
        original_request_config ? original_request_config : &runner.config();
    const auto physical=accuracy::qfnObservationSurface(runner.executionPlan(),surface_config);
    const auto surface=physical==accuracy::QFNObservationSurface::HomogeneousLocalTP
        ? static_cast<accuracy::QFNObservationSurface>(observation.at("surface").get<int>()):physical;
    accuracy::requireQFN(physical!=accuracy::QFNObservationSurface::HomogeneousLocalTP ||
        surface==accuracy::QFNObservationSurface::HomogeneousLocalTP || surface==accuracy::QFNObservationSurface::GPUCPULocalTP,
        "QFN observed TP path lost original prepared ownership classification");
    std::set<std::string> gpu;
    const auto add = [&](const GlobalDeviceAddress &address) {
        if (address.device_type==DeviceType::CUDA || address.device_type==DeviceType::ROCm)
            gpu.insert(address.toLocalDeviceId().toString());
    };
    for (const auto &address : runner.executionPlan().local_tp_devices) add(address);
    for (const auto &address : runner.executionPlan().local_pp_devices) add(address);
    if (surface == accuracy::QFNObservationSurface::FixedNativePipeline ||
        surface == accuracy::QFNObservationSurface::HomogeneousLocalPP)
        for (const auto& stage:runner.executionPlan().local_pp_stage_tp_info)
            for (const auto& member:stage.devices) add(member);
    add(runner.executionPlan().primary_device);
    if (!PerfStatsCollector::isDomainEnabled("forward_graph"))
        throw std::runtime_error("QFN observer requires actual forward_graph path evidence");
    const auto records = PerfStatsCollector::snapshot({"forward_graph"});
    json raw=json::array();
    const std::set<std::string_view> families = {
        "host_graph_completed_calls", "prefill_graph_phase", "decode_graph_phase", "decode_capture_policy",
        "full_graph_capture_executable_nodes", "full_graph_replay_calls", "segmented_plan_segments",
        "segmented_graph_capture_executable_nodes", "segmented_graph_capture_segments", "segmented_replay_segments",
        "retained_parent_transaction_zero_launches", "retained_parent_transaction_captures",
        "retained_parent_replays", "retained_parent_transaction_replays"};
    for (const auto &record : records)
    {
        if (!(record.count > 0 || record.value > 0)) continue;
        if (!families.contains(record.name)) continue;
        raw.push_back({{"domain", record.domain}, {"name", record.name}, {"device", record.device},
            {"phase", record.phase}, {"tags", record.tags}, {"count", record.count}, {"value", record.value}});
    }
    // Only the prior actual prepared-owner check can authorize a heterogeneous
    // boundary. Reuse the same pure certifier as the canonical all-stage gate.
    accuracy::qfnRequireGraphPathRecords(records, surface, gpu);
    (void)observation;
    return raw;
}

/**
 * @brief Read only the ordinary LocalTP host-publication owner's passive records.
 * @param participants Exact original admitted TP compute extent, independent of expert tier membership.
 * @return Validated cumulative actual one-row publications; no native probe.
 * @throws std::runtime_error If the required sampling family was not collected.
 */
std::uint64_t qfnTPHostPublications(std::size_t participants)
{
    if (!PerfStatsCollector::isDomainEnabled("sampling"))
        throw std::runtime_error("QFN LocalTP observer requires sampling publication evidence");
    const auto records = PerfStatsCollector::snapshot({"sampling"});
    return accuracy::qfnTPHostPublicationCount(records,participants);
}

/**
 * @brief Export passive completed per-rank path counters after original runner/model retirement.
 * @return Existing immutable terminal records only; no live probes or scheduling observations.
 * @note The caller owns final-retirement proof before entering this observation helper.
 */
json completedQFNRankPathRecords()
{
    json records=json::array();
    for(const auto& record:PerfStatsCollector::snapshot({"forward_graph","moe_overlay","moe_canonical_publication"}))
        if(record.count>0 || record.value>0)records.push_back({{"domain",record.domain},{"name",record.name},
            {"device",record.device},{"phase",record.phase},{"tags",record.tags},{"count",record.count},{"value",record.value}});
    return records;
}

/**
 * @brief Execute one shared corpus-v2 descriptor through exactly one admitted model.
 * @param workload Shared approved corpus and selected canonical topology.
 * @param output Fresh root-owned artifact directory; existing output is rejected.
 * @param engine_argc Existing runtime argument count.
 * @param engine_argv Existing runtime argument vector retained by the original main scope.
 * @param original_argc Complete observer argument count for canonical self-launch.
 * @param original_argv Original wrapper and engine argv, preserving its parser boundary.
 * @return Zero only for complete authentic observations/retirement/reset; no numeric verdict.
 */
int runQFNObserver(const json &workload, const std::filesystem::path &output,
                   int &engine_argc, char **&engine_argv, int original_argc, char **original_argv)
{
    json result={{"schema","llaminar.model-kld-observation.v2"},{"complete",false},
                 {"cases",json::array()},{"proofs",json::object()}};
    bool owns_output=false;
    bool distributed_joint=false;
    bool auto_gpu_pp=false;
    int observation_rank=-1;
    int coordinated_world_size=1;
    int coordinated_authority_rank=0;
    // This owner outlives selected runtime teardown on every original rank.
    // Excluded ranks wait in the same terminal outcome protocol, not in file polling.
    std::optional<MPIProcessSession> original_process_session;
    std::shared_ptr<MPIContext> original_discovery;
    const auto finish_original = [&](bool local_complete) {
        if (!original_discovery) return local_complete;
        return accuracy::qfnCompleteDiscoveryObservation(local_complete,[&](auto identity,auto outcome){
            return MPIRankInitializationConsensus::reach(original_discovery->communicator(),identity,outcome);
        });
    };
    try
    {
        using accuracy::requireQFN;
        auto config=OrchestrationConfigParser{}.parseArgs(engine_argc,engine_argv);
        const OrchestrationConfig original_request_config = config;
        const auto request=accuracy::QFNObserverRequest::parse(workload,config);
        const bool observed_pipeline=isObservedFixedNativePipeline(config);
        distributed_joint=accuracy::qfnDistributedCPUJointIntent(config);
        auto_gpu_pp=accuracy::qfnAutoGPUPipelineIntent(config);
        const bool coordinated_multi_rank=distributed_joint || auto_gpu_pp;
        const bool original_multi_rank=coordinated_multi_rank || observed_pipeline;
        const auto initial_launch = MPIBootstrap::detectMPIEnvironment();
        const int original_size = auto_gpu_pp
            ? (initial_launch.is_mpi_process ? initial_launch.detected_world_size : std::max(1, config.mpi_procs))
            : (original_multi_rank ? config.mpi_procs : 1);
        if(!original_multi_rank)requireQFN(!std::filesystem::exists(output),"QFN observer output directory must be fresh");
        if (original_multi_rank || MPIBootstrapPhase::classifyDeviceIntent(config) == BootstrapDeviceIntent::CpuOnly)
        {
            // Reuse production's NUMA/physical-core launch before creating an
            // output owner or admitting a model. The child parses the exact
            // original wrapper/engine arguments again; no Python affinity map
            // or rewritten config can override the canonical verifier.
            requireQFN(original_multi_rank || (config.mpi_procs == 1 && config.hostfile.empty() &&
                !config.execution_rank_selection), "QFN CPU observer requires explicit one-rank local bootstrap");
            const auto launch = MPIBootstrap::detectMPIEnvironment();
            requireQFN(!launch.is_mpi_process || auto_gpu_pp || launch.detected_world_size == original_size,
                       "QFN observer rejects unexpected bootstrap membership");
            const auto bootstrap = MPIBootstrapPhase{}.execute(config, original_argc, original_argv,
                MPIBootstrapArgumentPolicy::PreserveOriginalArguments);
            if (bootstrap.action == BootstrapResult::Action::EXIT)
                return bootstrap.exit_code;
        }
        if(!original_multi_rank) {
            owns_output=std::filesystem::create_directories(output);
            requireQFN(owns_output,"QFN observer cannot create its output directory");
        }
        result["corpus_manifest_digest"]=accuracy::qfnMetadataDigest(request.corpus());
        result["source_digest"]=accuracy::qfnMetadataDigest(request.corpus().at("source"));
        result["reference_report_digest"]=request.corpus().at("reference").at("report_digest");
        for(const char *key:{"backend","runtime_config_digest","arithmetic"}) result[key]=request.topology().at(key);
        result["topology_id"]=request.topology().at("id");
        const auto launch=MPIBootstrap::detectMPIEnvironment();
        requireQFN(!launch.is_mpi_process || auto_gpu_pp || launch.detected_world_size==original_size,
                   "QFN observer rejects unresolved original MPI launch membership");
        const auto original_selection=config.execution_rank_selection;
        if (observed_pipeline)
        {
            original_process_session.emplace(MPIProcessSession::initialize(engine_argc,engine_argv));
            original_discovery=MPIContextFactory::global();
            const auto prepared=RankInitializationLifecycle::execute({0,"qfn_original_observer_artifacts"},[&] {
                requireQFN(original_discovery->rank()==launch.detected_rank &&
                    original_discovery->world_size()==original_size,"QFN artifact owner lost original MPI membership");
                return accuracy::qfnCreateDiscoveryArtifactRoot(output,original_discovery->rank());
            },[&](auto identity,auto outcome){
                return MPIRankInitializationConsensus::reach(original_discovery->communicator(),identity,outcome);
            });
            requireQFN(prepared.succeeded(),"QFN original discovery artifact initialization failed");
        }
        auto startup=original_process_session
            ? RuntimeInitPhase().executeInSession(config,engine_argc,engine_argv,
                *original_process_session, RuntimeInitPhase::RunnerPreInitialize{})
            : RuntimeInitPhase().execute(config,engine_argc,engine_argv);
        if(observed_pipeline && !std::holds_alternative<AppContext>(startup)) {
            // Selection admitted no model on this original rank. Retain its
            // discovery owner until active runners retire, including failures.
            requireQFN(std::get<RuntimeInitExit>(startup)==RuntimeInitExit::Completed &&
                original_selection && launch.detected_rank>=0 &&
                launch.detected_rank<original_size && !original_selection->executionRank(launch.detected_rank),
                "QFN selected pipeline lost its active original runtime");
            publish(output/("rank-"+std::to_string(launch.detected_rank)+".json"),
                {{"schema","llaminar.qfn-observed-pipeline-rank.v1"},{"discovery_rank",launch.detected_rank},
                 {"discovery_size",original_size},{"execution_rank",nullptr},{"active",false},
                 {"runtime_config_digest",request.topology().at("runtime_config_digest")},
                 {"corpus_manifest_digest",result.at("corpus_manifest_digest")},{"native_retired",true}});
            return finish_original(true) ? 0 : 1;
        }
        requireQFN(std::holds_alternative<AppContext>(startup),"QFN runtime did not return its original model owner");
        auto context=std::move(std::get<AppContext>(startup));
        requireQFN(context.mpi_ctx &&
                   (auto_gpu_pp ? context.mpi_ctx->world_size() >= 2
                                : context.mpi_ctx->world_size() == (distributed_joint ? config.mpi_procs : 1)),
                   "QFN observer lost original MPI membership");
        observation_rank=context.mpi_ctx->rank();
        coordinated_world_size=context.mpi_ctx->world_size();
        requireQFN(bool(context.runner), "QFN observer lost its original runner");
        accuracy::requireQFNOriginalRank(context.runner->executionPlan(), observation_rank);
        const bool authority=context.coordinatedRequestRole()==CoordinatedRequestRole::Authority;
        coordinated_authority_rank=context.runner->coordinatedRootRank();
        if(observed_pipeline) {
            requireQFN(authority && original_selection &&
                original_selection->executionRank(launch.detected_rank)==observation_rank,
                "QFN fixed pipeline substituted its original selected request owner");
            requireQFN(std::filesystem::is_directory(output),"QFN original discovery artifact root is missing");
            owns_output=true; // Selected authority owns terminal numerical publication only.
            result["observed_pipeline_binding"]=observeFixedNativePipelineBinding(*context.runner,*context.mpi_ctx);
        }
        if(coordinated_multi_rank) {
            if(distributed_joint)
                requireQFN(coordinated_authority_rank==0,"QFN CPU joint observer lost original rank-zero authority");
            const auto ready=RankInitializationLifecycle::execute({0,"qfn_observer_output"},[&] {
                if(authority) {owns_output=std::filesystem::create_directories(output);return owns_output;}
                return true;
            },[&](auto identity,auto outcome){return MPIRankInitializationConsensus::reach(MPI_COMM_WORLD,identity,outcome);});
            requireQFN(ready.succeeded(),"QFN observer cannot create its original output owner");
        }
        auto &runner=*context.runner;
        runner.setSkipLogitsGatherDecode(false); runner.setSkipLogitsGatherPrefill(false);
        requireQFN(runner.prepareForInference(),"QFN production preparation failed");
        json rank_record={{"schema","llaminar.qfn-observer-rank.v1"},{"rank",observation_rank},
            {"world_size",coordinated_world_size},{"authority_rank",coordinated_authority_rank},
            {"role",authority?"authority":"follower"},{"runtime_config_digest",request.topology().at("runtime_config_digest")},
            {"corpus_manifest_digest",accuracy::qfnMetadataDigest(request.corpus())},{"complete",false}};
        const auto observe=[&](const ModelContextReuseContract &original_owner) {
        result["actual_owner"]=authenticateQFN(request,runner,original_owner,false,&original_request_config);
        rank_record["actual_owner"]=result["actual_owner"];
        const auto executable=sha256FileHex("/proc/self/exe");
        requireQFN(bool(executable),"QFN observer cannot authenticate its actual executable");
        result["native_identity"]={{"executable_sha256",*executable},
            {"actual_config_sha256",accuracy::qfnMetadataDigest(result["actual_owner"].at("actual_config"))},
            {"actual_source_descriptor_sha256",result["actual_owner"].at("source_file_set_identity")}};
        const bool local_tp=accuracy::qfnObservationSurface(runner.executionPlan(),&original_request_config)==accuracy::QFNObservationSurface::HomogeneousLocalTP;
        const auto publication_before=local_tp?qfnTPHostPublications(runner.executionPlan().local_tp_devices.size()):0;
        std::uint64_t expected_publications=0;
        std::uint64_t expected_prefill_rows=0;
        for(const auto &history:request.corpus().at("histories"))
        {
            result["cases"].push_back(observeFrozenHistory(runner,history,output,true));
            expected_publications+=history.at("decode_rows").get<std::uint64_t>();
            expected_prefill_rows+=history.at("prompt_ids").size();
        }
        const auto &reset=request.corpus().at("reset_control");
        json baseline, replay;
        for(const auto &history:request.corpus().at("histories"))
            if(history.at("id")==reset.at("history_id")) { replay=history; break; }
        const json original_history = replay;
        replay["id"]=reset.at("replay_id");
        if (accuracy::qfnResetComparisonPolicy(runner.config()) ==
            accuracy::QFNResetComparisonPolicy::SamePlacementLatePair)
        {
            // The ordinary scored histories stay untouched. A moving placement
            // may use different floating arithmetic than its early occurrence;
            // prove reset with two new complete requests under the same original
            // checked parent. Each observe call retains its public clearCache.
            const auto baseline_output = output / "reset-baseline";
            requireQFN(std::filesystem::create_directory(baseline_output),
                       "QFN reset baseline requires a fresh independent artifact owner");
            const auto scope = runner.withMoEOverlayInferencePlacementScope([&] {
                baseline = observeFrozenHistory(runner, original_history, baseline_output, true);
                result["reset_case"] = observeFrozenHistory(runner, replay, output, true);
            });
            requireQFN(scope.placement_epoch > 0 && scope.next_sequence_id > scope.first_sequence_id &&
                       scope.next_sequence_id - scope.first_sequence_id >= 2,
                       "QFN reset pair did not complete both requests under its original placement scope");
            result["reset_pair"] = {
                {"schema", "llaminar.qfn-reset-pair.v1"},
                {"history_id", reset.at("history_id")}, {"baseline", baseline},
                {"placement_scope", {{"placement_epoch", scope.placement_epoch},
                    {"first_sequence_id", scope.first_sequence_id},
                    {"next_sequence_id", scope.next_sequence_id}}}};
            expected_publications += original_history.at("decode_rows").get<std::uint64_t>();
            expected_prefill_rows += original_history.at("prompt_ids").size();
        }
        else
        {
            // Static retains the original early/late exact-byte contract.
            for(const auto &value:result["cases"])
                if(value.at("history_id")==reset.at("history_id")) { baseline=value; break; }
            result["reset_case"]=observeFrozenHistory(runner,replay,output,true);
        }
        expected_publications+=replay.at("decode_rows").get<std::uint64_t>();
        expected_prefill_rows+=replay.at("prompt_ids").size();
        if(local_tp)
        {
            const auto after=qfnTPHostPublications(runner.executionPlan().local_tp_devices.size());
            requireQFN(after>=publication_before && after-publication_before==expected_publications,
                       "QFN LocalTP did not publish every original committed row through its actual host gather");
            result["tp_host_publications"]={{"before",publication_before},{"after",after},
                {"observed_decodes_including_reset",expected_publications}};
        }
        requireQFN(qfnResetBytesEqual(baseline.at("logits_file").get<std::string>(),
                    result["reset_case"].at("logits_file").get<std::string>()),"QFN real request reset changed original logits bytes");
        result["path_records"]=requireQFNPath(runner,result["actual_owner"],&original_request_config);
        if (auto_gpu_pp)
            rank_record["path_records"]=result["path_records"];
        // Recheck original admitted source/policies before terminal teardown.
        requireQFN(authenticateQFN(request,runner,original_owner,false,&original_request_config)==result["actual_owner"],"QFN original owner/config changed across histories");
        if(observed_pipeline) {
            requireQFN(observeFixedNativePipelineBinding(runner,*context.mpi_ctx)==result["observed_pipeline_binding"],
                "QFN original selected fixed owners changed across histories");
            // The first forced token stages its pending input and contributes
            // no model row. Every observed decode row is one later true input.
            result["fixed_native_pipeline_terminal"]=observeFixedNativePipelineTerminal(
                runner, expected_prefill_rows+expected_publications);
        }
        };
        const auto record_follower=[&](const ModelContextReuseContract& original_owner) {
            if (auto_gpu_pp)
            {
                rank_record["actual_owner"]=authenticateQFN(request,runner,original_owner,false,&original_request_config);
                rank_record["path_records"]=requireQFNPath(runner,rank_record["actual_owner"],&original_request_config);
                return;
            }
            requireQFN(original_owner.prepared_routed_weight_plan && original_owner.physical_memory_authority &&
                original_owner.context,"QFN follower lost original admitted source/prepared/PMA authority");
            rank_record["actual_owner"]=authenticateQFN(request,runner,original_owner,true);
        };
        if(coordinated_multi_rank)
            accuracy::observeQFNCoordinatedWithFinalOwner(context.runner,authority,observe,record_follower);
        else accuracy::observeQFNWithFinalOwner(context.runner,observe);
        // Every rank reaches this publication only after its actual runner and
        // original model/native source retire. No follower writes final logits.
        if(coordinated_multi_rank) {
            if (!auto_gpu_pp)
                rank_record["path_records"]=completedQFNRankPathRecords();
            rank_record["native_retired"]=true;rank_record["complete"]=true;
            publish(output/("rank-"+std::to_string(observation_rank)+".json"),rank_record);
            if(!authority)return 0;
            json ranks=json::array();
            for(int rank=0;rank<coordinated_world_size;++rank)ranks.push_back("rank-"+std::to_string(rank)+".json");
            result["distributed_observer"]={{"world_size",coordinated_world_size},{"authority_rank",coordinated_authority_rank},{"rank_reports",ranks}};
        }
        if(observed_pipeline) {
            // The selected rank has retired the runner before publishing its
            // proof. Excluded ranks report only their original MPI retirement.
            const int original_owner=result.at("observed_pipeline_binding").at("original_owner").get<int>();
            publish(output/("rank-"+std::to_string(original_owner)+".json"),
                {{"schema","llaminar.qfn-observed-pipeline-rank.v1"},{"discovery_rank",original_owner},
                 {"discovery_size",original_size},{"execution_rank",observation_rank},{"active",true},
                 {"runtime_config_digest",request.topology().at("runtime_config_digest")},
                 {"corpus_manifest_digest",result.at("corpus_manifest_digest")},{"native_retired",true}});
        }
        requireQFN(PerfStatsCollector::flushFromEnv(),"QFN observer cannot publish original path counters");
        result["proofs"]={{"source_authenticated",true},{"production_path_authenticated",true},
            {"publication_authenticated",true},{"native_retired",true},{"reset_byte_equal",true}};
        result["complete"]=true;
    }
    catch(const std::exception &error)
    {
        result["error"]=error.what(); std::cerr<<error.what()<<'\n';
    }
    const bool locally_complete=result.at("complete").get<bool>();
    if (!finish_original(locally_complete))
    {
        result["complete"]=false;
        result["error"]="QFN original discovery rank failed before native retirement";
    }
    if(owns_output) publish(output/"logits.json",result);
    return result.at("complete").get<bool>()?0:1;
}


/** @brief Observe exact DeepSeek-V4, DeepSeek-V4.1, NemoChonk, or Qwen4Exp histories on admitted local or coordinated MPI ranks. */
int runFrozenHistoryObserver(const json &workload, const std::filesystem::path &output,
                             std::string_view expected_arch, std::string_view observation_schema,
                             int &engineArgc, char **&engineArgv, int argc, char **argv)
{
    auto config = OrchestrationConfigParser{}.parseArgs(engineArgc, engineArgv);
    const bool allow_multi_rank = expected_arch == "qwen4exp" || expected_arch == kDeepSeekV41Architecture;
    const auto model = std::filesystem::path(workload.at("model").get<std::string>());
    // A saved one-process plan explicitly selects its entire discovery world.
    // Keep that selection intact for RuntimeInit; never admit a singleton slice
    // of a larger world or infer the missing discovery extent from the slice.
    const bool local_membership = !config.execution_rank_selection ||
        (config.mpi_procs == 1 && *config.execution_rank_selection == ExecutionRankSelection::all(1));
    if (!std::filesystem::equivalent(model, config.model_path) || config.mpi_procs < 0 ||
        (!allow_multi_rank && config.mpi_procs > 1) || !config.hostfile.empty() || !local_membership || retainsMTPGraphCapacity(config.mtp) || config.prefix_cache.enabled)
        throw std::invalid_argument("DeepSeek-V4 panel requires its exact source, one local rank, MTP off and prefix disabled");
    const auto &histories = workload.at("cases");
    if (!histories.is_array() || histories.size() < 3 || histories.size() > 32)
        throw std::invalid_argument("DeepSeek-V4 panel requires distinct frozen histories");
    const int vocabulary = workload.at("vocabulary").get<int>();
    std::set<std::string> names;
    std::set<std::vector<int>> prompts;
    for (const auto &history : histories)
    {
        const auto id = history.at("id").get<std::string>();
        const auto prompt = history.at("prompt_ids").get<std::vector<int>>();
        const auto teachers = history.at("continuation_ids").get<std::vector<int>>();
        const auto depth = history.at("decode_rows").get<std::size_t>();
        if (id.empty() || id.starts_with('.') || id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_") != std::string::npos ||
            !names.insert(id).second || prompt.empty() || !prompts.insert(prompt).second || !depth || depth > 256 ||
            teachers.size() != depth + 1 || history.at("context_group").get<std::string>().empty())
            throw std::invalid_argument("Invalid DeepSeek-V4 frozen history coordinates or teacher extent");
        for (const auto *sequence : {&prompt, &teachers})
            for (const int token : *sequence)
                if (token < 0 || token >= vocabulary) throw std::invalid_argument("DeepSeek-V4 teacher outside vocabulary");
    }
    const auto bootstrap = MPIBootstrapPhase{}.execute(config, argc, argv, MPIBootstrapArgumentPolicy::PreserveOriginalArguments);
    if (bootstrap.action == BootstrapResult::Action::EXIT) return bootstrap.exit_code;
    const auto launch = MPIBootstrap::detectMPIEnvironment();
    bool created_output = false;
    if (!launch.is_mpi_process)
    {
        if (!std::filesystem::create_directories(output)) throw std::invalid_argument("DeepSeek-V4 observation requires fresh output");
        created_output = true;
    }
    auto startup = RuntimeInitPhase().execute(config, engineArgc, engineArgv);
    if (!std::holds_alternative<AppContext>(startup)) throw std::runtime_error("DeepSeek-V4 runtime did not admit its model");
    auto context = std::move(std::get<AppContext>(startup));
    const bool coordinated_multi_rank = context.mpi_ctx && context.mpi_ctx->world_size() > 1;
    if (!context.runner || !context.mpi_ctx ||
        (!allow_multi_rank && context.mpi_ctx->world_size() != 1))
        throw std::runtime_error("Frozen-history observer lost its one-rank full-vocabulary authority");
    const bool authority = !coordinated_multi_rank ||
        context.coordinatedRequestRole() == CoordinatedRequestRole::Authority;
    if (!coordinated_multi_rank &&
        (context.runner->architecture() != expected_arch || context.runner->vocabSize() != vocabulary))
        throw std::runtime_error("Frozen-history observer lost its one-rank full-vocabulary authority");
    if (!created_output)
    {
        if (coordinated_multi_rank)
        {
            const auto ready = RankInitializationLifecycle::execute({0, "frozen_observer_output"}, [&] {
                return authority ? std::filesystem::create_directories(output) : true;
            }, [&](auto identity, auto outcome) {
                return MPIRankInitializationConsensus::reach(MPI_COMM_WORLD, identity, outcome);
            });
            if (!ready.succeeded()) throw std::invalid_argument("DeepSeek-V4 observation requires fresh output");
        }
        else if (!std::filesystem::create_directories(output))
        {
            throw std::invalid_argument("DeepSeek-V4 observation requires fresh output");
        }
    }
    auto &runner = *context.runner;
    runner.setSkipLogitsGatherDecode(false);
    runner.setSkipLogitsGatherPrefill(false);
    json result = {{"schema", std::string(observation_schema)},
        {"cases", json::array()}, {"actual_config", json::parse(serializeOrchestrationConfig(runner.config()))}};
    if (coordinated_multi_rank)
    {
        result["distributed_observer"] = {
            {"world_size", context.mpi_ctx->world_size()},
            {"authority_rank", runner.coordinatedRootRank()},
        };
    }
    const auto observe = [&](const ModelContextReuseContract &owner) {
        if (runner.architecture() != expected_arch || runner.vocabSize() != vocabulary)
            throw std::runtime_error("Frozen-history observer lost its full-vocabulary authority");
        // Coordinated multi-rank preparation (e.g. ExpertOverlay economy calibration)
        // must be driven solely by the authority while followers are inside runMPIWorkerLoop().
        if (!runner.prepareForInference()) throw std::runtime_error("Frozen-history production preparation failed");
        if (owner.context->architecture() != expected_arch || !std::filesystem::equivalent(model, owner.context->path()))
            throw std::runtime_error("Frozen-history prepared source changed");
        result["actual_rank_plan"] = runner.executionPlan().toString();
        result["prepared_rank_plan"] = owner.prepared_weight_plan.toString();
        result["prefix_restore_enabled"] = runner.config().prefix_cache.enabled;
        if (const auto &placement = owner.prepared_routed_weight_plan; placement && placement->enabled)
        {
            auto &tiers = result["loaded_expert_tiers"] = json::array();
            for (std::size_t i = 0; i < placement->routed_tiers.size(); ++i)
            {
                const auto &tier = placement->routed_tiers[i];
                json participants = json::array(), layers = json::array();
                for (const auto &domain : placement->domains)
                    if (domain.name == tier.domain)
                        for (const auto &device : domain.participants) participants.push_back(device.toString());
                for (const auto &layer : placement->placements)
                    layers.push_back({{"layer", layer.layer}, {"owned_experts",
                        std::count(layer.routed_expert_tier.begin(), layer.routed_expert_tier.end(), static_cast<int>(i))}});
                if (participants.empty() || layers.empty()) throw std::runtime_error("DeepSeek-V4 lost its loaded expert tier");
                tiers.push_back({{"name", tier.name}, {"domain", tier.domain}, {"participants", std::move(participants)},
                    {"resolved_live_experts", tier.resolved_live_experts_per_layer}, {"prepared_layers", std::move(layers)}});
            }
        }
        for (const auto &history : histories) result["cases"].push_back(observeFrozenHistory(runner, history, output));
        // Complete reset evidence: every authored history is re-observed after the
        // original set and byte-compared, not only the first one. For Dynamic
        // CPU-joint ExpertOverlay placements, pin the placement epoch across each
        // late baseline/replay pair so moving dynamic placement does not conflate
        // arithmetic drift with request-reset state leakage.
        const auto replayDirectory = output / "reset";
        if (!std::filesystem::create_directory(replayDirectory)) throw std::runtime_error("Cannot create reset artifact directory");
        const bool same_placement_late_pair =
            runner.config().moe_rebalance.mode == MoERebalanceRuntimeMode::Dynamic &&
            owner.prepared_routed_weight_plan &&
            owner.prepared_routed_weight_plan->routed_tiers.size() > 1u &&
            MoEExpertOwnerMap::usesCPUJointFragments(*owner.prepared_routed_weight_plan);
        json reset_cases = json::array();
        if (same_placement_late_pair)
        {
            const auto baselineDirectory = output / "reset-baseline";
            if (!std::filesystem::create_directory(baselineDirectory))
                throw std::runtime_error("Cannot create reset baseline directory");
            const auto scope = runner.withMoEOverlayInferencePlacementScope([&] {
                for (const auto &history : histories)
                {
                    const auto id = history.at("id").get<std::string>();
                    const auto baseline = observeFrozenHistory(runner, history, baselineDirectory);
                    const auto replay = observeFrozenHistory(runner, history, replayDirectory);
                    if (!qfnResetBytesEqual(baseline.at("logits_file").get<std::string>(),
                                            replay.at("logits_file").get<std::string>()))
                        throw std::runtime_error("DeepSeek-V4 reset changed original full-vocabulary bytes for history " + id);
                    json record = replay;
                    record["byte_equal"] = true;
                    reset_cases.push_back(std::move(record));
                }
            });
            result["reset_placement_scope"] = {
                {"placement_epoch", scope.placement_epoch},
                {"first_sequence_id", scope.first_sequence_id},
                {"next_sequence_id", scope.next_sequence_id},
            };
        }
        else
        {
            for (const auto &history : histories)
            {
                const auto &original = result["cases"].at(reset_cases.size());
                const auto id = history.at("id").get<std::string>();
                const auto replay = observeFrozenHistory(runner, history, replayDirectory);
                if (!qfnResetBytesEqual(original.at("logits_file").get<std::string>(),
                                        replay.at("logits_file").get<std::string>()))
                    throw std::runtime_error("DeepSeek-V4 reset changed original full-vocabulary bytes for history " + id);
                json record = replay;
                record["byte_equal"] = true;
                reset_cases.push_back(std::move(record));
            }
        }
        result["reset_cases"] = std::move(reset_cases);
        accuracy::requireDeepSeekV4ResetEvidence(result.at("cases"), result.at("reset_cases"));
        // Legacy first-case record stays the raw observation (no byte_equal flag).
        result["reset_case"] = [&] {
            json value = result.at("reset_cases").front();
            value.erase("byte_equal");
            return value;
        }();
    };
    if (coordinated_multi_rank)
    {
        accuracy::observeQFNCoordinatedWithFinalOwner(
            context.runner,
            authority,
            observe,
            [&](const ModelContextReuseContract &owner) {
                if (owner.context->architecture() != expected_arch ||
                    !std::filesystem::equivalent(model, owner.context->path()))
                    throw std::runtime_error("Frozen-history follower prepared source changed");
            });
        if (!authority) return 0;
    }
    else
    {
        accuracy::observeQFNWithFinalOwner(context.runner, observe);
    }
    if (!PerfStatsCollector::flushFromEnv()) throw std::runtime_error("Cannot publish DeepSeek-V4 production path counters");
    result["complete"] = true;
    result["native_retired"] = true;
    result["reset_byte_equal"] = true;
    publish(output / "logits.json", result);
    return 0;
}


/**
 * @brief Read one requested graph-stable snapshot and publish its raw words.
 *
 * The snapshot callback has already published a host-visible FP32 view for the
 * requested semantic key (logical-row projected). This helper copies the full
 * value, records exact layout, and writes the raw words to the output boundary
 * namespace for later cross-arm byte comparison. It never re-enters the graph
 * or re-executes anything.
 *
 * @param key Requested semantic snapshot key.
 * @param info Captured publication view; empty means the key was not captured.
 * @param output Arm artifact root; raw words are written under boundary/.
 * @return JSON description with rows/cols and raw-word artifact path, or a
 *         precise absence record.
 * @throws std::runtime_error For malformed captured data.
 */
json captureBoundarySnapshot(const std::string &key, const SnapshotInfo &info,
                             const std::filesystem::path &output,
                             int boundary_logical_row)
{
    const auto layout = [&]() -> json
    {
        return {{"rows", info.rows}, {"cols", info.cols}, {"size", info.size},
            {"integer", info.isInteger()}, {"publication", static_cast<int>(info.publication)},
            {"semantic_axis", static_cast<int>(info.semantic_axis)},
            {"data", info.data != nullptr}};
    };
    if (!info)
        return {{"key", key}, {"present", false}, {"reason", "not_captured"},
            {"requested_logical_row", boundary_logical_row}};
    /*
     * An unexpected captured layout is recorded as precise absence evidence,
     * never as an observed row and never as a fabricated run. The verifier
     * will report this key as unresolved/missing instead of comparing bytes
     * whose coordinates are unknown.
     */
    if (info.isInteger() || !info.data || info.size == 0 ||
        info.rows == 0 || info.cols == 0)
        return {{"key", key}, {"present", false}, {"reason", "unsupported_layout"},
            {"requested_logical_row", boundary_logical_row},
            {"layout", layout()}};
    const std::size_t words = info.rows * info.cols;
    if (words != info.size)
        return {{"key", key}, {"present", false}, {"reason", "changed_size"},
            {"requested_logical_row", boundary_logical_row},
            {"expected_words", words}, {"layout", layout()}};
    const auto safe = [](std::string_view value) {
        std::string result;
        for (const char c : value)
            result += std::isalnum(static_cast<unsigned char>(c)) ? c : '_';
        return result;
    };
    const std::string leaf = "boundary-" + safe(key) + ".f32";
    const auto directory = output / "boundary";
    // create_directories returns false when the directory already exists;
    // only genuine creation failures or a non-directory occupant are fatal.
    std::error_code boundary_ec;
    std::filesystem::create_directories(directory, boundary_ec);
    if (boundary_ec || !std::filesystem::is_directory(directory))
        throw std::runtime_error("Chunk-invariance boundary artifact directory cannot be created");
    const auto path = directory / leaf;
    const auto bytes = std::span<const std::byte>(
        reinterpret_cast<const std::byte *>(info.data), words * sizeof(float));
    {
        std::ofstream stream(path, std::ios::binary);
        stream.write(reinterpret_cast<const char *>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
        if (!stream) throw std::runtime_error("Cannot write boundary snapshot artifact: " + key);
    }
    json intervals = json::array();
    for (const auto &range : info.row_ownership.intervals)
        intervals.push_back({{"begin", range.begin}, {"count", range.count}});
    /*
     * The captured view carries the logical (real) row count in its 2D shape;
     * the requested boundary row is the terminal live row, i.e. the final
     * entry of the per-sequence contiguous prefix. Record the frozen authored
     * provenance too, when present, so the verifier can prove which physical
     * rows produced the words without re-querying any live stage.
     */
    json authored = nullptr;
    if (info.authored_token_rows)
        authored = {{"physical_rows", info.authored_token_rows->physicalRows},
            {"repeats_per_row", info.authored_token_rows->repeatsPerRow},
            {"slice_first_row", info.authored_token_rows->sliceFirstRow},
            {"requests", [&]() {
                json values = json::array();
                for (const auto &request : info.authored_token_rows->requests)
                    values.push_back({{"prefix_rows", request.prefixRows},
                        {"live_rows", request.liveRows},
                        {"row_offset", request.rowOffset},
                        {"row_capacity", request.rowCapacity},
                        {"payload_row_offset", request.payloadRowOffset},
                        {"first_required_logical_row", request.firstRequiredLogicalRow}});
                return values;
            }()}};
    return {{"key", key}, {"present", true},
        {"requested_logical_row", boundary_logical_row},
        {"rows", info.rows}, {"cols", info.cols}, {"words", words},
        {"bytes", bytes.size()},
        {"byte_sha256", *sha256BytesHex(std::string_view(
            reinterpret_cast<const char *>(bytes.data()), bytes.size()))},
        {"artifact", std::filesystem::path("boundary") / leaf},
        {"owned_intervals", intervals},
        {"authored_token_rows", authored}};
}

/**
 * @brief Resolve an exact per-accelerator snapshot capacity from model metadata.
 * @param model Parsed DeepSeek-V4 GGUF metadata.
 * @param max_bucket_rows Largest physical bucket that may be captured.
 * @param keys Requested semantic snapshot keys.
 * @return Bounded capacity envelope for the parity graph-stable arena.
 *
 * The envelope charges each requested key by its worst-case per-row words
 * (hidden or vocabulary for terminal rows) times the largest retained bucket
 * width, with a low-overhead safety multiplier and a fixed arena slot margin.
 * It is deliberately conservative but not open-ended: a request that wants a
 * huge per-row surface must declare it explicitly instead of growing silently.
 */
GraphSnapshotMemoryCapacity boundarySnapshotCapacity(const GGUFModel &model, int max_bucket_rows,
                                                     const std::vector<std::string> &keys)
{
    /*
     * DSV4's block-activation width is the hyper-connection expansion: the
     * GGUF embedding_length is the narrow pre-attention width, while every
     * layer read/write and the head read operate on hc * embedding_length
     * columns (hyper_connection.count from the model metadata).
     */
    const std::size_t hidden = model.embedding_length ? model.embedding_length : 1;
    std::size_t hc = 1;
    if (const auto found = model.metadata.find("deepseek4.hyper_connection.count");
        found != model.metadata.end())
        hc = std::max<std::size_t>(1, found->second.asUInt32());
    const std::size_t block_width = hc * hidden;
    const std::size_t head_dim = model.key_length ? model.key_length
        : (model.head_count ? model.embedding_length / model.head_count : hidden);
    const std::size_t attention_words = model.head_count * head_dim;
    const std::size_t vocabulary = model.vocab_size ? model.vocab_size : 1;
    const std::size_t rows = static_cast<std::size_t>(std::max(1, max_bucket_rows));
    std::size_t total = 0;
    for (const auto &key : keys)
    {
        // LM_HEAD is a terminal single-row value; charging it at the full
        // bucket width would over-reserve arena bytes for a one-row bank.
        if (key == "LM_HEAD" || key.find("_LM_HEAD") != std::string::npos)
        {
            total += vocabulary * sizeof(float);
            continue;
        }
        // Block writes (GR_WRITE/ATTENTION_RESIDUAL/FFN_RESIDUAL) are hc-wide;
        // attention context is heads x head_dim; everything else is one hidden
        // row of the terminal/branch read.
        const std::size_t per_row =
            key.find("RESIDUAL") != std::string::npos ||
            key.find("GR_WRITE") != std::string::npos ||
            key.find("MIXES") != std::string::npos
                ? std::max(block_width, attention_words)
                : key.find("ATTENTION_CONTEXT") != std::string::npos
                    ? std::max(attention_words, block_width)
                    : block_width;
        total += rows * per_row * sizeof(float);
    }
    // Per-accelerator capacity includes the decode graph's one-row banks and a
    // modest slot/metadata margin; shared-reuse arenas take the largest family
    // member, so charging the full ladder once is a safe upper bound.
    total = total + rows * block_width * sizeof(float) + 4 * 1024 * 1024;
    return GraphSnapshotMemoryCapacity{.per_accelerator_bytes = total};
}

/**
 * @brief Observe one >4096-token frozen prompt through the production runner.
 * @param workload Chunk-invariance descriptor with an explicit chunk cap.
 * @param output Exclusive fresh output directory.
 * @return Complete geometry-verified bank receipt.
 * @throws std::runtime_error For admission, tokenizer, replay or geometry failure.
 */
json runChunkInvarianceObserver(const json &workload, const std::filesystem::path &output,
                                int &engineArgc, char **&engineArgv, int argc, char **argv)
{
    auto config = OrchestrationConfigParser{}.parseArgs(engineArgc, engineArgv);
    const auto model = std::filesystem::path(workload.at("model").get<std::string>());
    if (!std::filesystem::equivalent(model, config.model_path) || config.mpi_procs < 0 || config.mpi_procs > 1 ||
        !config.hostfile.empty() || config.execution_rank_selection || retainsMTPGraphCapacity(config.mtp) ||
        config.prefix_cache.enabled)
        throw std::invalid_argument("Chunk invariance requires its exact source, one local rank, MTP off and prefix disabled");
    const int vocabulary = workload.at("vocabulary").get<int>();
    const int requested_max = workload.at("prefill_max_bucket_size").get<int>();
    const int requested_segment = workload.at("overlay_segment_rows").get<int>();
    if (!config.prefill_max_bucket_size || *config.prefill_max_bucket_size != requested_max)
        throw std::invalid_argument("Chunk invariance requires an explicit matching --prefill-max-bucket-size");
    if (requested_segment > requested_max)
        throw std::invalid_argument("Chunk invariance segment rows may not exceed the requested bucket cap");
    if (config.moe_routed_prefill.overlay_segment_rows != requested_segment)
        throw std::invalid_argument("Chunk invariance requires an explicit matching --moe-overlay-prefill-segment-rows");
    /*
     * Optional declared boundary snapshot set (diagnostic-only, default off).
     * Keys are semantic snapshot keys produced by the retained participant
     * replay; each one is captured through the production graph-stable
     * snapshot machinery, so no new graph/path is introduced.
     */
    const bool boundary_requested = workload.contains("boundary_snapshots");
    std::vector<std::string> boundary_keys;
    int boundary_logical_row = -1;
    if (boundary_requested)
    {
        const auto &boundary = workload.at("boundary_snapshots");
        if (!boundary.is_object() || !boundary.contains("keys") || !boundary.contains("logical_row"))
            throw std::invalid_argument("Chunk-invariance boundary_snapshots requires keys and logical_row");
        for (const auto &key : boundary.at("keys"))
        {
            if (!key.is_string() || key.get<std::string>().empty())
                throw std::invalid_argument("Chunk-invariance boundary key must be a non-empty semantic name");
            boundary_keys.push_back(key.get<std::string>());
        }
        if (boundary_keys.empty() || boundary_keys.size() > 32)
            throw std::invalid_argument("Chunk-invariance boundary set must be bounded to 1..32 keys");
        boundary_logical_row = boundary.at("logical_row").get<int>();
        if (boundary_logical_row < 0)
            throw std::invalid_argument("Chunk-invariance boundary logical row must be non-negative");
    }
    /*
     * The requested boundary keys may name layer-relative checkpoints with
     * {first}/{mid}/{last} placeholders. They are resolved against the model's
     * own GGUF block_count, never a hard-coded layer count, so the declared
     * checkpoints track the admitted model geometry.
     */
    std::shared_ptr<ModelLoader> boundary_loader;
    if (boundary_requested)
    {
        boundary_loader = std::make_shared<ModelLoader>();
        if (!boundary_loader->loadModel(model.string()))
            throw std::runtime_error("Chunk-invariance boundary request cannot read the model GGUF header");
        const GGUFModel *native = boundary_loader->ggufDirectory();
        const int layers = native && native->block_count > 0
            ? static_cast<int>(native->block_count) : 0;
        if (layers <= 0)
            throw std::runtime_error("Chunk-invariance boundary request cannot resolve model layer count");
        auto resolve_layer = [&](std::string_view token) -> std::string
        {
            if (token == "{first}") return "0";
            if (token == "{mid}") return std::to_string(layers / 2);
            if (token == "{last}") return std::to_string(layers - 1);
            return std::string(token);
        };
        std::vector<std::string> resolved;
        for (const auto &key : boundary_keys)
        {
            std::string result;
            std::size_t cursor = 0;
            while (cursor < key.size())
            {
                const auto open = key.find('{', cursor);
                if (open == std::string::npos)
                {
                    result.append(key, cursor, std::string::npos);
                    break;
                }
                result.append(key, cursor, open - cursor);
                const auto close = key.find('}', open);
                if (close == std::string::npos)
                    throw std::invalid_argument("Chunk-invariance boundary key has an unclosed placeholder: " + key);
                result += resolve_layer(std::string_view(key).substr(open, close - open + 1));
                cursor = close + 1;
            }
            resolved.push_back(std::move(result));
        }
        boundary_keys = std::move(resolved);
        for (const auto &key : boundary_keys)
            if (key.find('{') != std::string::npos && key.find('}') != std::string::npos)
                throw std::invalid_argument("Chunk-invariance boundary key used an unknown placeholder: " + key);
    }
    const auto &case_value = workload.at("case");
    const auto id = case_value.at("id").get<std::string>();
    const auto depth = case_value.at("decode_rows").get<std::size_t>();
    if (id.empty() || id.starts_with('.') ||
        id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_") != std::string::npos ||
        !depth || depth > 64 || case_value.at("context_group").get<std::string>().empty() ||
        case_value.at("prompt_text").get<std::string>().empty() ||
        case_value.at("continue_text").get<std::string>().empty())
        throw std::invalid_argument("Invalid chunk-invariance case coordinates");
    const auto bootstrap = MPIBootstrapPhase{}.execute(config, argc, argv, MPIBootstrapArgumentPolicy::PreserveOriginalArguments);
    if (bootstrap.action == BootstrapResult::Action::EXIT) return bootstrap.exit_code;
    if (!std::filesystem::create_directories(output)) throw std::invalid_argument("Chunk invariance requires fresh output");
    /*
     * When boundary snapshots are requested, declare the graph-stable snapshot
     * topology before runner initialization, exactly like the existing parity
     * path. The capacity envelope is derived from the model's own GGUF header
     * metadata (no tensor payload is read) and the admitted ladder bound, so
     * the requested boundary keys never silently grow the arena.
     */
    GraphSnapshotMemoryCapacity boundary_capacity;
    if (boundary_requested)
    {
        const int ladder_rows = std::min(config.max_seq_len,
            config.moe_routed_prefill.overlay_segment_rows);
        boundary_capacity = boundarySnapshotCapacity(*boundary_loader->ggufDirectory(),
            ladder_rows, boundary_keys);
    }
    auto startup = RuntimeInitPhase().execute(config, engineArgc, engineArgv,
        boundary_requested
            ? RuntimeInitPhase::RunnerPreInitialize([&](IOrchestrationRunner &runner)
              {
                  if (!runner.setSnapshotMemoryCapacity(boundary_capacity))
                      throw std::runtime_error("Chunk invariance could not declare boundary snapshot capacity: " +
                          runner.lastError());
                  runner.setSnapshotCaptureFilter(boundary_keys);
                  runner.enableSnapshotCapture();
              })
            : RuntimeInitPhase::RunnerPreInitialize{});
    if (!std::holds_alternative<AppContext>(startup)) throw std::runtime_error("Chunk invariance runtime did not admit its model");
    auto context = std::move(std::get<AppContext>(startup));
    if (!context.runner || !context.mpi_ctx || context.mpi_ctx->world_size() != 1 ||
        context.runner->architecture() != kDeepSeekV4Architecture || context.runner->vocabSize() != vocabulary ||
        !context.tokenizer)
        throw std::runtime_error("Chunk invariance lost its one-rank full-vocabulary tokenizer authority");
    auto &runner = *context.runner;
    runner.setSkipLogitsGatherDecode(false);
    runner.setSkipLogitsGatherPrefill(false);
    if (!runner.prepareForInference()) throw std::runtime_error("Chunk invariance production preparation failed");
    // Production tokenizer: exactly the encoding used by the ordinary oneshot path.
    const auto prompt = context.tokenizer->encode(case_value.at("prompt_text").get<std::string>(), false, false);
    if (prompt.size() <= 4096)
        throw std::invalid_argument("Chunk invariance requires an actual prompt longer than 4096 tokens: got " +
            std::to_string(prompt.size()));
    const auto continue_ids = context.tokenizer->encode(case_value.at("continue_text").get<std::string>(), false, false);
    if (continue_ids.size() <= depth)
        throw std::invalid_argument("Chunk invariance continuation text is shorter than the teacher extent");
    std::vector<int> teachers(continue_ids.begin(), continue_ids.begin() + static_cast<std::ptrdiff_t>(depth + 1));
    for (const int token : prompt)
        if (token < 0 || token >= vocabulary) throw std::invalid_argument("Chunk invariance prompt outside vocabulary");
    for (const int token : teachers)
        if (token < 0 || token >= vocabulary) throw std::invalid_argument("Chunk invariance teacher outside vocabulary");
    const json history = {{"id", id}, {"context_group", case_value.at("context_group")},
        {"prompt_ids", prompt}, {"continuation_ids", teachers}, {"decode_rows", depth}};
    json result = {{"schema", "llaminar.deepseek4-chunk-invariance-observation.v1"},
        {"requested_max_bucket", requested_max},
        {"requested_overlay_segment_rows", requested_segment},
        {"admitted_overlay_segment_rows", config.moe_routed_prefill.overlay_segment_rows},
        {"prompt_ids", prompt}, {"prompt_ids_sha256", accuracy::qfnMetadataDigest(json(prompt))},
        {"continuation_ids", teachers},
        {"actual_config", json::parse(serializeOrchestrationConfig(runner.config()))}};
    json observation;
    // The runner retires inside the final-owner callback: capture all
    // runner-owned coordinates and the passive evidence before it returns.
    std::string primary_device;
    std::vector<PerfStatRecord> records;
    accuracy::observeQFNWithFinalOwner(context.runner, [&](const ModelContextReuseContract &owner) {
        if (owner.context->architecture() != kDeepSeekV4Architecture || !std::filesystem::equivalent(model, owner.context->path()))
            throw std::runtime_error("Chunk invariance prepared source changed");
        result["actual_rank_plan"] = runner.executionPlan().toString();
        result["prepared_rank_plan"] = owner.prepared_weight_plan.toString();
        primary_device = runner.executionPlan().primary_device.toLocalDeviceId().toString();
        observation = observeFrozenHistory(runner, history, output, false,
            boundary_requested
                ? std::function<void(IOrchestrationRunner &, json &)>(
                      [&](IOrchestrationRunner &active, json &boundary_rows)
                      {
                          for (const auto &key : boundary_keys)
                          {
                              const auto info = active.getSnapshotWithShape(key);
                              boundary_rows.push_back(captureBoundarySnapshot(
                                  key, info, output, boundary_logical_row));
                          }
                      })
                : std::function<void(IOrchestrationRunner &, json &)>{});
        records = PerfStatsCollector::snapshot({"forward_graph"});
    });
    const auto geometry = verifyChunkGeometry(records, static_cast<int>(prompt.size()), requested_max,
        primary_device, id);
    result["case"] = observation;
    result["chunk_geometry"] = geometry;
    if (boundary_requested)
    {
        result["boundary_request"] = {{"schema", "llaminar.deepseek4-chunk-boundary-request.v1"},
            {"logical_row", boundary_logical_row},
            {"keys", boundary_keys},
            {"declared_keys", workload.at("boundary_snapshots").at("keys")},
            {"capacity_bytes", boundary_capacity.per_accelerator_bytes}};
    }
    if (!PerfStatsCollector::flushFromEnv()) throw std::runtime_error("Cannot publish chunk-invariance path counters");
    result["complete"] = true;
    result["native_retired"] = true;
    publish(output / "logits.json", result);
    return result;
}

/** @brief Execute the exact production runner with fixed token histories. */
int main(int argc, char **argv)
{
    // Ownership starts before this frontend creates MPI or runtime state.
    if (auto terminal = llaminar2::MPISessionOwner::enterProcess(argc, argv)) return *terminal;
    llaminar2::GPUDeviceProcessLifetime gpu_lifetime;
    json result={{"complete",false},{"passed",false},{"diagnostic_only",true},{"cases",json::array()}};
    std::filesystem::path output;
    // The QFN observer keeps its original failure publication. The DeepSeek-V4
    // observer owns a fresh directory: a rejected request must neither create
    // that directory nor replace a receipt that another run already published.
    enum class FailureReceipt { Publish, OnlyIntoExistingUnpublishedDirectory };
    auto failure_receipt = FailureReceipt::Publish;
    try
    {
        if (argc >= 4 && std::string_view(argv[1]) == "--describe-config" && std::string_view(argv[2]) == "--")
        {
            std::vector<char *> described_argv{argv[0]};
            for(int i=3;i<argc;++i) described_argv.push_back(argv[i]);
            const auto exact_argv=std::vector<std::string>(described_argv.begin()+1,described_argv.end());
            described_argv.push_back(nullptr);
            const auto parsed=OrchestrationConfigParser{}.parseArgs(int(described_argv.size())-1,described_argv.data());
            const auto document=json::parse(serializeOrchestrationConfig(parsed));
            std::cout<<json({{"schema","llaminar.model-kld-described-config.v1"},
                {"config",document},{"runtime_config_digest",accuracy::qfnMetadataDigest(document)},
                {"engine_argv",exact_argv},
                {"qfn_canonical_intent",accuracy::qfnCanonicalConfigurationIntent(parsed)},
                {"qfn_arithmetic_intent",accuracy::qfnActualArithmeticIntent()}}).dump(2)<<'\n';
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--help")
        {
            std::cout << "llaminar_model_kld_canary --workload FILE --output DIR -- ENGINE_ARGS\n";
            return 0;
        }
        if (argc < 8 || std::string_view(argv[1]) != "--workload" ||
            std::string_view(argv[3]) != "--output" || std::string_view(argv[5]) != "--")
            throw std::invalid_argument("Require --workload FILE --output DIR -- ENGINE_ARGS");
        const std::filesystem::path input = argv[2];
        output = argv[4];
        std::vector<char *> engine_argv{argv[0]};
        for (int index=6; index<argc; ++index) engine_argv.push_back(argv[index]);
        int engine_argc = static_cast<int>(engine_argv.size());
        engine_argv.push_back(nullptr);
        char **engine_argv_pointer = engine_argv.data();
        json workload;
        try { std::ifstream(input) >> workload; }
        catch (...) { std::filesystem::create_directories(output); throw; }
        if (workload.value("schema", std::string{}) == "llaminar.model-kld-workload.v2")
            return runQFNObserver(workload, output, engine_argc, engine_argv_pointer, argc, argv);
        if (workload.value("schema", std::string{}) == "llaminar.deepseek4-frozen-history.v1")
        {
            failure_receipt = FailureReceipt::OnlyIntoExistingUnpublishedDirectory;
            return runFrozenHistoryObserver(workload, output, kDeepSeekV4Architecture,
                                            "llaminar.deepseek4-frozen-observation.v1",
                                            engine_argc, engine_argv_pointer, argc, argv);
        }
        if (workload.value("schema", std::string{}) == "llaminar.deepseek41-frozen-history.v1")
        {
            failure_receipt = FailureReceipt::OnlyIntoExistingUnpublishedDirectory;
            return runFrozenHistoryObserver(workload, output, kDeepSeekV41Architecture,
                                            "llaminar.deepseek41-frozen-observation.v1",
                                            engine_argc, engine_argv_pointer, argc, argv);
        }
        if (workload.value("schema", std::string{}) == "llaminar.nemochonk-frozen-history.v1")
        {
            failure_receipt = FailureReceipt::OnlyIntoExistingUnpublishedDirectory;
            return runFrozenHistoryObserver(workload, output, kNemoChonkArchitecture,
                                            "llaminar.nemochonk-frozen-observation.v1",
                                            engine_argc, engine_argv_pointer, argc, argv);
        }
        if (workload.value("schema", std::string{}) == "llaminar.qwen4exp-frozen-history.v1")
        {
            failure_receipt = FailureReceipt::OnlyIntoExistingUnpublishedDirectory;
            return runFrozenHistoryObserver(workload, output, "qwen4exp",
                                            "llaminar.qwen4exp-frozen-observation.v1",
                                            engine_argc, engine_argv_pointer, argc, argv);
        }
        if (workload.value("schema", std::string{}) == "llaminar.deepseek4-chunk-invariance.v1")
        {
            failure_receipt = FailureReceipt::OnlyIntoExistingUnpublishedDirectory;
            runChunkInvarianceObserver(workload, output, engine_argc, engine_argv_pointer, argc, argv);
            return 0;
        }
        std::filesystem::create_directories(output);
        throw std::invalid_argument("Legacy v1 KLD canary is retired; require schema llaminar.model-kld-workload.v2");
    }
    catch (const std::exception &error)
    {
        result["error"]=error.what();
        std::cerr << error.what() << '\n';
    }
    result["complete"]=true;
    if (!output.empty() && (failure_receipt == FailureReceipt::Publish ||
            (std::filesystem::is_directory(output) && !std::filesystem::exists(output/"logits.json"))))
        publish(output/"logits.json",result);
    return result["passed"].get<bool>() ? 0 : 1;
}
