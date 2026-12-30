/**
 * @file PlanningForwardWeightWork.cpp
 * @brief Bind model operands to exact admitted TP/PP and phase-specific ownership.
 *
 * WeightShardGeometryResolver remains the one semantic sharding calculation;
 * PreparedWeightRepresentationContract remains the one conversion policy.
 * Expert operands use a single whole instance even when a tier has no initial
 * residency: the routing/capacity authority determines whether work is issued.
 * No inferred transfer path, physical allocation or execution timing lives here.
 * Exact projection geometry carries both local N/K and the complete original
 * participant partition; it grants no executable topology or movement mode.
 * Source-bound classifications and layer indices are retained once by planning
 * metadata, independently of physical endpoint selection and arithmetic policy.
 */
#include "utils/DebugEnv.h"
#include "planning/PlanningForwardWeightWork.h"
#include "loaders/HyperConnectionControl.h"
#include "planning/OrchestrationCandidateAdmission.h"
#include "execution/moe/MoEOverlayCapacityAdmission.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>

namespace llaminar2
{
    PlanningOrdinaryWeightKind planningOrdinaryWeightKind(WeightRole role, std::string_view source) noexcept
    {
        // These model-owned matrices use ordinary storage (Other) but execute
        // real projections. Do not change their loading/packing identity or
        // guess from rank: APE, gains and the integer routing table are not GEMMs.
        if (role == WeightRole::Other)
        {
            const auto stem = weightOperandStem(source);
            if (stem == "output_hc_fn.weight" || stem == "hc_attn_fn.weight" || stem == "hc_ffn_fn.weight" ||
                stem == "attn_q_a.weight" || stem == "attn_q_b.weight" || stem == "attn_kv.weight" ||
                stem == "attn_output_b.weight" || stem == "attn_compressor_kv.weight" ||
                stem == "attn_compressor_gate.weight" || stem == "indexer_compressor_kv.weight" ||
                stem == "indexer_compressor_gate.weight")
                return PlanningOrdinaryWeightKind::Projection;
        }
        switch (role)
        {
        case WeightRole::Embedding: return PlanningOrdinaryWeightKind::Embedding;
        case WeightRole::ImmutableRowTable: return PlanningOrdinaryWeightKind::ExternalLookup;
        case WeightRole::MoERouter: return PlanningOrdinaryWeightKind::Router;
        case WeightRole::DeepSeekV4NativeProjection:
        case WeightRole::LMHead: case WeightRole::AttentionQ: case WeightRole::AttentionK:
        case WeightRole::AttentionV: case WeightRole::AttentionWO: case WeightRole::FusedQKV:
        case WeightRole::GDNProjection: case WeightRole::GDNAlphaBetaProjection:
        case WeightRole::HyperConnectionProjection: case WeightRole::SparseIndexerProjection:
        case WeightRole::PerLayerEmbeddingProjection: case WeightRole::PredictorProjection:
        case WeightRole::FFNGate: case WeightRole::FFNUp: case WeightRole::FFNDown:
        case WeightRole::SharedExpertGate: case WeightRole::SharedExpertUp: case WeightRole::SharedExpertDown:
            return PlanningOrdinaryWeightKind::Projection;
        case WeightRole::Norm: case WeightRole::OutputNorm: case WeightRole::Bias:
        case WeightRole::GDNSsmParam: case WeightRole::SharedExpertInputGate:
        case WeightRole::HyperConnectionNorm: case WeightRole::SparseIndexerNorm:
        case WeightRole::PerLayerEmbeddingNorm: case WeightRole::PerLayerEmbeddingConvolution:
        case WeightRole::DeepSeekV4HashTable: case WeightRole::DeepSeekV4Operator:
            return PlanningOrdinaryWeightKind::NonProjection;
        default: return PlanningOrdinaryWeightKind::Unclassified;
        }
    }

    /** @brief The V4 mixer runs on selected hidden rows, unlike QFN's pre-selection HC read. */
    static bool selectedHeadMixer(std::string_view source) noexcept
    {
        return source == "output_hc_fn.weight" || source == "output_hc_base.weight" || source == "output_hc_scale.weight";
    }

    bool planningTerminalWeight(WeightRole role, int layer, std::string_view source) noexcept
    {
        return role == WeightRole::LMHead || role == WeightRole::OutputNorm || selectedHeadMixer(source) ||
            (layer < 0 && (role == WeightRole::HyperConnectionProjection || role == WeightRole::HyperConnectionNorm));
    }

    int planningWeightInvocationRows(WeightRole role, int rows, std::string_view source)
    {
        if (rows <= 0) throw std::invalid_argument("Planning weight work requires positive live rows");
        return role == WeightRole::LMHead || role == WeightRole::OutputNorm || selectedHeadMixer(source) ? 1 : rows;
    }

    PlanningExpertExecutionShare::PlanningExpertExecutionShare(
        PlanningExpertExecution execution, int experts, int assignment_participants, int tier_index)
        : execution_(execution), experts_(experts),
          assignment_participants_(assignment_participants), tier_index_(tier_index)
    {
        if (experts < 0 || assignment_participants <= 0)
            throw std::invalid_argument("Expert work requires nonnegative population and positive assignment degree");
        switch (execution)
        {
        case PlanningExpertExecution::OwnedExperts:
        case PlanningExpertExecution::ReplicatedExperts:
            if (assignment_participants != 1)
                throw std::invalid_argument("Owned or replicated expert work cannot be divided by participant count");
            break;
        case PlanningExpertExecution::BalancedReplicaAssignment:
            break;
        default:
            throw std::invalid_argument("Unknown expert work execution policy");
        }
    }

    PlanningExpertWorkExpectation PlanningExpertExecutionShare::uniformExpectation(
        int model_experts, int top_k, size_t token_rows) const
    {
        if (model_experts <= 0 || top_k <= 0 || top_k > model_experts || experts_ > model_experts)
            throw std::invalid_argument("Uniform expert work requires a valid router population, top-k and eligible subset");
        if (token_rows == 0 || experts_ == 0) return {0.0, 0.0};
        const double selected = static_cast<double>(top_k) / model_experts;
        const double eligible = static_cast<double>(experts_) / assignment_participants_;
        // Only independence across tokens is assumed. Each token's top-k is
        // without replacement, so one particular expert is selected with K/E.
        // log1p/expm1 avoid losing tiny hit probabilities through cancellation.
        const double hit = top_k == model_experts ? 1.0 :
            -std::expm1(static_cast<double>(token_rows) * std::log1p(-selected));
        return {eligible * selected * static_cast<double>(token_rows), eligible * hit};
    }

    PlanningExpertWorkExpectation PlanningRoutedExpertWeightWork::uniformExpectation(size_t token_rows) const
    {
        if (execution_shares.empty())
            throw std::logic_error("Routed work has no phase-specific execution ownership");
        PlanningExpertWorkExpectation result{0.0, 0.0};
        for (const auto &share : execution_shares)
        {
            const auto work = share.uniformExpectation(expert_count, routes_per_token, token_rows);
            result.routed_rows += work.routed_rows;
            result.nonempty_experts += work.nonempty_experts;
        }
        return result;
    }

    WeightShardMatrix PlanningRoutedExpertWeightWork::projectionMatrix(WeightRole role) const
    {
        const size_t slot = role == WeightRole::MoEExpertGate ? 0 : role == WeightRole::MoEExpertUp ? 1 :
            role == WeightRole::MoEExpertDown ? 2 : throw std::invalid_argument("Expert work requires a routed projection role");
        const auto &operand = gate_up_down[slot];
        const auto &source = operand.geometry.matrix();
        if (operand.role != role || !source || source->instances != 1 || !source->rows || !source->columns)
            throw std::invalid_argument("Expert work requires the exact source projection matrix");
        if (!projection_ownership) return *source;
        const auto projection = projection_ownership->projection(role);
        if (projection_ownership->geometry().experts != expert_count ||
            source->rows != static_cast<size_t>(projection.source_rows) ||
            source->columns != static_cast<size_t>(projection.source_columns))
            throw std::invalid_argument("Expert work source disagrees with admitted projection ownership");
        // This is the preparation authority's interval, not a new TP quotient.
        // Both original N and K windows belong to that immutable source value;
        // an input shard must not be priced as the complete original K.
        return {static_cast<size_t>(projection.rows), static_cast<size_t>(projection.columns), 1};
    }

    PlanningExpertWorkExpectation PlanningRoutedExpertWeightWork::projectionExpectation(
        WeightRole role, size_t token_rows) const
    {
        (void)projectionMatrix(role); // Authenticate the semantic source before pricing its population.
        if (projection_ownership && projection_ownership->hasMovableProjectionSet() &&
            projection_ownership->projection(role).residence != MoEProjectionResidence::ExpertOwner)
            return PlanningExpertExecutionShare(PlanningExpertExecution::ReplicatedExperts, expert_count)
                .uniformExpectation(expert_count, routes_per_token, token_rows);
        return uniformExpectation(token_rows);
    }

    namespace
    {
        /**
         * @brief Join a compiled endpoint to admitted logical tier quotas, not aggregate physical copies.
         *
         * One physical endpoint may participate in more than one logical tier.
         * Keep those populations separate: each tier has its own execution and
         * replica-assignment policy. Discovery rank IDs are not used in this
         * join because admission has already compacted execution membership.
         */
        std::vector<PlanningExpertExecutionShare> executionShares(
            const AdmittedOrchestrationCandidate &candidate, const DevicePlanConfig &device,
            const std::optional<AdmittedMoELayerView> &overlay, std::span<const MoEOverlayBoundTierParticipant> participants, int layer,
            int model_experts, size_t ordinary_experts, PlanningMainForwardPhase phase,
            std::optional<MoEExpertProjectionOwnership> &projection_ownership,
            std::optional<PlanningRoutedShardWork> &shard_work)
        {
            if (!overlay)
            {
                const auto policy = candidate.rankPlans().at(device.world_rank).runtime.routed_expert_compute_policy;
                if (policy == RoutedExpertComputePolicy::Replicated)
                    return {{PlanningExpertExecution::ReplicatedExperts, model_experts, 1, 0}};
                if ((policy != RoutedExpertComputePolicy::Apportioned &&
                     policy != RoutedExpertComputePolicy::GateUpOwnedDownColumns) ||
                    ordinary_experts > static_cast<size_t>(model_experts))
                    throw std::logic_error("Whole-expert planning work requires replicated or apportioned execution");
                return {{PlanningExpertExecution::OwnedExperts, static_cast<int>(ordinary_experts), 1, 0}};
            }
            const auto &plan = overlay->placement;
            const auto &capacity = overlay->capacity;
            const auto footprint = std::find_if(capacity.layer_footprints.begin(), capacity.layer_footprints.end(),
                [&](const auto &entry) { return entry.layer_idx == layer; });
            if (footprint == capacity.layer_footprints.end() || capacity.num_experts != model_experts)
                throw std::logic_error("Expert work has no matching admitted layer/population");
            const size_t layer_index = static_cast<size_t>(footprint - capacity.layer_footprints.begin());
            std::vector<PlanningExpertExecutionShare> result;
            for (const auto &participant : participants)
            {
                if (participant.world_rank != device.world_rank || participant.device != device.device) continue;
                const auto &tier = plan.routed_tiers.at(participant.tier_index);
                const auto *quota = capacity.tier(participant.tier_index);
                const auto domain = std::find_if(plan.domains.begin(), plan.domains.end(),
                    [&](const auto &entry) { return entry.name == tier.domain; });
                if (!quota || domain == plan.domains.end())
                    throw std::logic_error("Expert work references an absent admitted tier/domain");
                const int copies = quota->participant_live_copies.at(participant.domain_participant_index).at(layer_index);
                if (domain->routed_compute_policy == RoutedExpertComputePolicy::Apportioned ||
                    domain->routed_compute_policy == RoutedExpertComputePolicy::GateUpOwnedDownColumns)
                    result.emplace_back(PlanningExpertExecution::OwnedExperts, copies, 1, participant.tier_index);
                else if (domain->routed_compute_policy == RoutedExpertComputePolicy::TensorSharded)
                {
                    const auto coordinate = participant.domain_participant_index;
                    const int logical_experts = quota->live_experts_per_layer.at(layer_index);
                    if (copies != logical_experts || copies < 0 || copies > model_experts ||
                        coordinate < 0 || static_cast<size_t>(coordinate) >= domain->participants.size())
                        throw std::logic_error("Tensor-shard work requires the exact admitted tier population");
                    if (device.device.is_cpu() && domain->participants.size() == 1)
                    {
                        // Capacity admits CPU TP1 as an ordinary complete owner.
                        if (!quota->shard_cohorts.empty())
                            throw std::logic_error("CPU TP1 unexpectedly owns a fragmented source");
                        result.emplace_back(PlanningExpertExecution::OwnedExperts, copies, 1, participant.tier_index);
                        continue;
                    }
                    // The fixed DevicePlanConfig only names a projection policy
                    // on continuation graphs. Routed-only endpoints receive their
                    // policy and fragment geometry from the admitted tier.
                    if ((device.execution_role == DeviceExecutionMemoryRole::ContinuationGraph &&
                         device.routed_compute_policy != domain->routed_compute_policy) ||
                        (device.device.is_gpu() &&
                         (domain->scope != ExecutionDomainScope::RANK_LOCAL ||
                          domain->owner_rank != device.world_rank)) ||
                        (device.device.is_cpu() &&
                         domain->scope != ExecutionDomainScope::NODE_LOCAL &&
                         domain->scope != ExecutionDomainScope::GLOBAL) ||
                        projection_ownership || !result.empty())
                        throw std::logic_error("Tensor-shard work requires one admitted cohort per physical endpoint");
                    const auto &cohort = quota->shard_cohorts.at(layer_index);
                    if (!cohort || cohort->source().layer_idx != layer ||
                        cohort->participants().size() != domain->participants.size())
                        throw std::logic_error("Tensor-shard work has no original admitted layer fragment");
                    const auto &member = cohort->participants()[coordinate];
                    if (member.participant_id != participant.participant_id || member.world_rank != device.world_rank ||
                        member.address != domain->participants[coordinate] || member.address.toLocalDeviceId() != device.device)
                        throw std::logic_error("Tensor-shard work has a foreign admitted participant");
                    shard_work = PlanningRoutedShardWork{participant.tier_index, cohort, static_cast<size_t>(coordinate)};
                    projection_ownership = cohort->ownership(coordinate);
                    // Each fragment executes every routed expert selected on
                    // this row. Within-expert N/K, rather than row count, is
                    // the partition represented by its physical admission.
                    result.emplace_back(PlanningExpertExecution::ReplicatedExperts, copies, 1, participant.tier_index);
                }
                else if (domain->routed_compute_policy == RoutedExpertComputePolicy::Replicated)
                {
                    if (copies != quota->live_experts_per_layer.at(layer_index))
                        throw std::logic_error("Replicated expert work requires the complete admitted tier population");
                    // Production already owns the phase predicate. Prefill's
                    // balanced assignment is an explicit prediction; decode
                    // executes the complete resident population on every replica.
                    const bool assigned = phase == PlanningMainForwardPhase::Prefill && domain->usesParticipantAssignedPrefill();
                    result.emplace_back(assigned ? PlanningExpertExecution::BalancedReplicaAssignment :
                        PlanningExpertExecution::ReplicatedExperts, copies,
                        assigned ? static_cast<int>(domain->participants.size()) : 1, participant.tier_index);
                }
                else throw std::logic_error("Overlay whole-expert work has an unsupported compute policy");
            }
            if (result.empty() || (shard_work && result.size() != 1))
                throw std::logic_error("Routed work endpoint has absent or overlapping tensor-shard tier ownership");
            return result;
        }

        /** @return Whether this exact participant retains a named alternate weight authority. */
        bool hasSet(const DevicePlanConfig &device, AdditionalPersistentWeightSet set)
        {
            return std::find(device.additional_weight_sets.begin(), device.additional_weight_sets.end(), set) !=
                device.additional_weight_sets.end();
        }

        /** @brief Reject vector/parent metadata where a single projection is required. */
        void requireMatrix(const PlanningWeightOperand &weight)
        {
            const auto &matrix = weight.geometry.matrix();
            if (!matrix || matrix->instances != 1 || matrix->rows == 0 || matrix->columns == 0)
                throw std::invalid_argument("Main-forward projection has no complete single-matrix shape: " + weight.source_name);
        }

        /** @return Ordinary arithmetic category, with unknown roles retained explicitly. */
        PlanningOrdinaryWeightWork classify(PlanningWeightOperand weight)
        {
            switch (planningOrdinaryWeightKind(weight.role, weight.source_name))
            {
            case PlanningOrdinaryWeightKind::Embedding:
                requireMatrix(weight);
                return PlanningEmbeddingWeight{std::move(weight)};
            case PlanningOrdinaryWeightKind::Projection:
                requireMatrix(weight);
                return PlanningProjectionWeight{std::move(weight)};
            case PlanningOrdinaryWeightKind::Router:
                requireMatrix(weight);
                return PlanningRouterWeight{std::move(weight)};
            case PlanningOrdinaryWeightKind::NonProjection:
                return PlanningNonProjectionWeight{std::move(weight)};
            default:
                return PlanningUnclassifiedWeight{std::move(weight)};
            }
        }
    }

    std::vector<PlanningParticipantWeightWork> compilePlanningForwardWeightWork(
        const PlanningModelMetadata &model, const AdmittedOrchestrationCandidate &candidate,
        PlanningMainForwardPhase phase)
    {
        if (phase != PlanningMainForwardPhase::Prefill && phase != PlanningMainForwardPhase::Decode)
            throw std::invalid_argument("Unknown main-forward planning phase");
        const auto &profile = model.memoryProfile();
        const int main_layers = model.mainLayerCount();
        const auto &ranks = candidate.rankPlans();
        const auto &membership = candidate.membership().discoveryRanks();
        const bool explicit_head = model.firstTensorWithRole(WeightRole::LMHead).has_value();
        const auto embedding = model.firstTensorWithRole(WeightRole::Embedding);
        std::vector<PlanningParticipantWeightWork> result;
        result.reserve(candidate.devicePlans().size());
        for (const auto &device : candidate.devicePlans())
        {
            if (device.world_rank < 0 || static_cast<size_t>(device.world_rank) >= ranks.size() ||
                ranks[device.world_rank].rank != device.world_rank || device.activation_seq_len <= 0)
                throw std::logic_error("Main-forward work requires exact admitted rank and row geometry");
            const auto &rank = ranks[device.world_rank];
            const int first = std::max(0, device.first_layer);
            const int last = std::min(main_layers - 1, device.last_layer < 0 ? main_layers - 1 : device.last_layer);
            if (first > last)
                throw std::logic_error("Main-forward participant has no main-model layer interval");
            const auto overlay = candidate.expertLayer(first);
            const auto participants = overlay
                ? MoEOverlayCapacityAdmission::boundParticipants(overlay->placement)
                : std::vector<MoEOverlayBoundTierParticipant>{};
            const bool continuation = device.execution_role == DeviceExecutionMemoryRole::ContinuationGraph;
            const bool routed = !overlay || device.serial_routed_expert_participant_count > 0;
            const bool head = continuation && rank.has_lm_head && last == main_layers - 1;
            const bool decode = phase == PlanningMainForwardPhase::Decode;
            const bool full_decode = decode && hasSet(device, AdditionalPersistentWeightSet::ReplicatedDenseDecode);
            const bool full_embedding = full_decode || (decode && hasSet(device, AdditionalPersistentWeightSet::MirroredDecodeEmbedding));
            // Terminal ownership also applies to prefill's compact final-row
            // projection. It does not follow the transformer's row count or
            // whether this request currently enables speculative generation.
            const bool full_head = full_decode || device.mtp_terminal_logits_layout ==
                MTPTerminalLogitsLayout::FullVocabularyPerParticipant;
            WeightShardGeometryResolver sharded(profile, device.device, device.shard_index, device.total_shards,
                device.tensor_parallel_assignment);
            WeightShardGeometryResolver replicated(profile, device.device);
            PlanningParticipantWeightWork work{device.world_rank, membership.at(device.world_rank), device.device,
                first, last, device.activation_seq_len, {}, {}};
            std::map<int, std::array<std::optional<PlanningWeightOperand>, 3>> experts;
            std::map<int, size_t> ordinary_expert_counts;

            // Materialized decode mirrors replace the primary invocation view;
            // they do not add a second execution of each projection. A tied
            // output head similarly reuses source bytes with different semantics.
            const auto operand = [&](const PlanningClassifiedTensor &view, WeightRole role, bool complete,
                                     std::optional<size_t> expert_instances = {}) {
                const auto &tensor = view.tensor();
                const auto &resolver = complete ? replicated : sharded;
                auto geometry = [&] {
                    if (role == WeightRole::LMHead && view.role() == WeightRole::Embedding)
                    {
                        auto semantic = tensor;
                        // Ask the canonical schema for head, not embedding,
                        // sharding. All other source metadata stays borrowed.
                        semantic.name = "output.weight";
                        return resolver.resolve(semantic, expert_instances);
                    }
                    return resolver.resolve(view, expert_instances);
                }();
                return PlanningWeightOperand{tensor.name, role, tensor.layer_index, tensor.quant_type,
                    PreparedWeightRepresentationContract::resolve(role, tensor.quant_type, tensor.name, profile.architecture,
                        debugEnv().gemm.gdn_projection_arithmetic, debugEnv().gemm.moe_router_arithmetic),
                    std::move(geometry), PreparedWeightRepresentationContract::operandPrecision(
                        role, tensor.quant_type, tensor.name, profile.architecture, debugEnv().gemm.gdn_projection_arithmetic, debugEnv().gemm.moe_router_arithmetic)};
            };
            const auto appendTensor = [&](size_t tensor_index) {
                const auto view = model.classifiedTensor(tensor_index);
                const auto &tensor = view.tensor();
                // Learned predictors are a separate transaction. Retaining depth
                // fifteen does not execute fifteen extra main blocks per token.
                if (tensor.layer_index >= main_layers ||
                    (tensor.layer_index >= 0 && (tensor.layer_index < first || tensor.layer_index > last))) return;
                const auto role = view.role();
                // Capacity is not execution volume. The request compositor
                // mandatorily prices this source through the admitted native
                // lookup compiler, including actual storage/channel owners.
                if (planningOrdinaryWeightKind(role) == PlanningOrdinaryWeightKind::ExternalLookup) return;
                if (isRoutedExpertRole(role))
                {
                    // A dense-only continuation domain owns router work, not
                    // an expert service endpoint. Zero initial quota is a
                    // different case: its bound endpoint still has this shape.
                    if (!routed) return;
                    if (tensor.layer_index < 0 || profile.expert_count <= 0 || profile.expert_used_count <= 0 ||
                        profile.expert_used_count > profile.expert_count)
                        throw std::invalid_argument("Routed work has invalid layer or top-k geometry");
                    const size_t slot = role == WeightRole::MoEExpertGate ? 0 : role == WeightRole::MoEExpertUp ? 1 : 2;
                    auto &entry = experts[tensor.layer_index][slot];
                    if (entry) throw std::invalid_argument("Duplicate routed projection: " + tensor.name);
                    entry = operand(view, role, true, 1);
                    requireMatrix(*entry);
                    if (!overlay)
                    {
                        const auto local = sharded.resolve(view).matrix();
                        if (!local) throw std::invalid_argument("Routed source has no participant geometry");
                        const auto [position, inserted] = ordinary_expert_counts.emplace(tensor.layer_index, local->instances);
                        if (!inserted && position->second != local->instances)
                            throw std::invalid_argument("Routed projections disagree on participant expert ownership");
                    }
                    return;
                }
                if (!continuation) return;
                if (role == WeightRole::Embedding && !device.owns_embedding) return;
                if (planningTerminalWeight(role, tensor.layer_index, tensor.name) && !head) return;
                // Static F-shard graphs bind the original shared triplet
                // from their TP partition, including when dense decode uses
                // full replicas for the other operands.
                const bool shared_fragment = device.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded &&
                    (role == WeightRole::SharedExpertGate || role == WeightRole::SharedExpertUp ||
                     role == WeightRole::SharedExpertDown);
                const bool complete = role == WeightRole::Embedding ? full_embedding :
                    role == WeightRole::LMHead ? full_head : full_decode && !shared_fragment;
                work.ordinary.push_back(classify(operand(view, role, complete)));
            };
            // Global roles and each owned layer preserve their original local
            // directory order. Unowned layers are never scanned or classified.
            for(const size_t index:model.globalTensorIndices())appendTensor(index);
            for(int layer=first;layer<=last;++layer)
                for(const size_t index:model.layerTensorIndices(layer))appendTensor(index);
            if (head && !explicit_head)
            {
                if (!embedding)
                    throw std::invalid_argument("Main-forward output has neither explicit nor tied source weights");
                work.ordinary.push_back(classify(operand(model.classifiedTensor(*embedding), WeightRole::LMHead, full_head)));
            }
            for (auto &[layer, triplet] : experts)
            {
                if (!triplet[0] && profile.architecture == "nemochonk" && triplet[1])
                    triplet[0] = triplet[1];
                if (!triplet[0] || !triplet[1] || !triplet[2])
                    throw std::invalid_argument("Incomplete routed FFN at layer " + std::to_string(layer));
                const auto &gate = *triplet[0]->geometry.matrix();
                const auto &up = *triplet[1]->geometry.matrix();
                const auto &down = *triplet[2]->geometry.matrix();
                if (gate != up || gate.rows != down.columns || gate.columns != down.rows)
                    throw std::invalid_argument("Incompatible routed FFN projection geometry at layer " + std::to_string(layer));
                auto &routed_work = work.routed.emplace_back(layer, profile.expert_count, profile.expert_used_count,
                    std::array{std::move(*triplet[0]), std::move(*triplet[1]), std::move(*triplet[2])});
                routed_work.execution_shares = executionShares(candidate, device, overlay, participants, layer,
                    profile.expert_count, overlay ? 0 : ordinary_expert_counts.at(layer), phase,
                    routed_work.projection_ownership, routed_work.shard_work);
                const auto *ownership = device.weight_residency.projectionOwnership();
                if (device.routed_compute_policy == RoutedExpertComputePolicy::GateUpOwnedDownColumns)
                {
                    // Overlay device inputs describe the fixed, zero-owner
                    // BOM; resolved expert bytes belong to the separate admitted
                    // capacity certificate. Do not pretend that fixed BOM is a
                    // fully selected residency or independently reprice it.
                    // Bind the same pure preparation geometry to the capacity
                    // authority's exact routed-domain coordinate instead.
                    const auto endpoint = std::find_if(participants.begin(), participants.end(), [&](const auto &entry) {
                        return entry.world_rank == device.world_rank && entry.device == device.device;
                    });
                    if (!device.device.is_gpu() || !overlay || endpoint == participants.end() ||
                        std::count_if(participants.begin(), participants.end(), [&](const auto &entry) {
                            return entry.world_rank == device.world_rank && entry.device == device.device;
                        }) != 1 || gate.rows > size_t(std::numeric_limits<int>::max()) ||
                        gate.columns > size_t(std::numeric_limits<int>::max()))
                        throw std::logic_error("Projection work requires one exact admitted GPU domain binding");
                    const auto &plan = overlay->placement;
                    const auto &tier = plan.routed_tiers.at(endpoint->tier_index);
                    const auto domain = std::find_if(plan.domains.begin(), plan.domains.end(),
                        [&](const auto &entry) { return entry.name == tier.domain; });
                    if (domain == plan.domains.end() || domain->routed_compute_policy != device.routed_compute_policy)
                        throw std::logic_error("Projection work lost its admitted routed-domain policy");
                    routed_work.projection_ownership = MoEExpertProjectionOwnership::gateUpOwnedDownColumns(
                        {profile.expert_count, static_cast<int>(gate.columns), static_cast<int>(gate.rows)},
                        endpoint->domain_participant_index, static_cast<int>(domain->participants.size()));
                }
                if (routed_work.projection_ownership)
                {
                    if (ownership && *ownership != *routed_work.projection_ownership)
                        throw std::logic_error("Projection work and explicit prepared residency disagree");
                    for (auto role : {WeightRole::MoEExpertGate, WeightRole::MoEExpertUp, WeightRole::MoEExpertDown})
                        (void)routed_work.projectionMatrix(role);
                }
                else if (ownership && ownership->movableProjections() != DeviceMoEProjectionSet::CompleteExpert)
                    throw std::logic_error("Whole-expert work cannot silently consume a projection-only residency");
            }
            result.push_back(std::move(work));
        }
        if (result.empty()) throw std::logic_error("Main-forward work has no admitted participants");
        return result;
    }

    std::vector<PlanningParticipantWeightWork> compilePlanningMTPDraftHopWork(
        const PlanningModelMetadata &model, const AdmittedOrchestrationCandidate &candidate)
    {
        const auto &profile = model.memoryProfile();
        const int main_layers = model.mainLayerCount();
        const int total_layers = profile.totalLayerCount();
        const auto &ranks = candidate.rankPlans();
        const auto &membership = candidate.membership().discoveryRanks();
        const bool explicit_head = model.firstTensorWithRole(WeightRole::LMHead).has_value();
        const auto embedding = model.firstTensorWithRole(WeightRole::Embedding);
        const auto &mtp = candidate.config().mtp;
        const bool sidecar_replicated =
            mtp.sidecar_dense_policy == MTPSidecarDensePolicy::ReplicatedPerParticipant;

        std::vector<PlanningParticipantWeightWork> result;
        result.reserve(candidate.devicePlans().size());
        if (total_layers <= main_layers)
        {
            for (const auto &device : candidate.devicePlans())
                result.push_back({device.world_rank, membership.at(device.world_rank), device.device,
                    main_layers, main_layers - 1, 1, {}, {}});
            return result;
        }
        const int predictor_first = main_layers;
        const int predictor_last = total_layers - 1;
        const auto layerHasRoutedExperts = [&](int layer) {
            if (profile.expert_count <= 0) return false;
            for (const size_t tensor_index : model.layerTensorIndices(layer))
                if (isRoutedExpertRole(model.classifiedTensor(tensor_index).role()))
                    return true;
            return false;
        };
        const auto predictor_overlay = layerHasRoutedExperts(predictor_first)
            ? candidate.expertLayer(predictor_first) : std::optional<AdmittedMoELayerView>{};
        const auto predictor_participants = predictor_overlay
            ? MoEOverlayCapacityAdmission::boundParticipants(predictor_overlay->placement)
            : std::vector<MoEOverlayBoundTierParticipant>{};

        for (const auto &device : candidate.devicePlans())
        {
            if (device.world_rank < 0 || static_cast<size_t>(device.world_rank) >= ranks.size() ||
                ranks[device.world_rank].rank != device.world_rank || device.activation_seq_len <= 0)
                throw std::logic_error("MTP draft-hop work requires exact admitted rank and row geometry");
            const auto &rank = ranks[device.world_rank];
            const int main_last = std::min(main_layers - 1,
                device.last_layer < 0 ? main_layers - 1 : device.last_layer);
            const bool continuation = device.execution_role == DeviceExecutionMemoryRole::ContinuationGraph;
            const bool head = continuation && rank.has_lm_head && main_last == main_layers - 1;
            const bool bound_predictor_routed = predictor_overlay
                ? std::any_of(predictor_participants.begin(), predictor_participants.end(), [&](const auto &entry) {
                      return entry.world_rank == device.world_rank && entry.device == device.device;
                  })
                : head;
            const bool routed = bound_predictor_routed &&
                (!predictor_overlay || device.serial_routed_expert_participant_count > 0);

            PlanningParticipantWeightWork work{device.world_rank, membership.at(device.world_rank), device.device,
                (head || routed) ? predictor_first : main_layers,
                (head || routed) ? predictor_last : main_layers - 1,
                1, {}, {}};
            if (!head && !routed)
            {
                result.push_back(std::move(work));
                continue;
            }

            const bool full_decode = hasSet(device, AdditionalPersistentWeightSet::ReplicatedDenseDecode);
            const bool full_dense = full_decode || sidecar_replicated;
            const bool full_head = full_decode || device.mtp_terminal_logits_layout ==
                MTPTerminalLogitsLayout::FullVocabularyPerParticipant;
            WeightShardGeometryResolver sharded(profile, device.device, device.shard_index, device.total_shards,
                device.tensor_parallel_assignment);
            WeightShardGeometryResolver replicated(profile, device.device);
            std::map<int, std::array<std::optional<PlanningWeightOperand>, 3>> experts;
            std::map<int, size_t> ordinary_expert_counts;

            const auto operand = [&](const PlanningClassifiedTensor &view, WeightRole role, bool complete,
                                     std::optional<size_t> expert_instances = {}) {
                const auto &tensor = view.tensor();
                const auto &resolver = complete ? replicated : sharded;
                auto geometry = [&] {
                    if (role == WeightRole::LMHead && view.role() == WeightRole::Embedding)
                    {
                        auto semantic = tensor;
                        semantic.name = "output.weight";
                        return resolver.resolve(semantic, expert_instances);
                    }
                    return resolver.resolve(view, expert_instances);
                }();
                return PlanningWeightOperand{tensor.name, role, tensor.layer_index, tensor.quant_type,
                    PreparedWeightRepresentationContract::resolve(role, tensor.quant_type, tensor.name, profile.architecture,
                        debugEnv().gemm.gdn_projection_arithmetic, debugEnv().gemm.moe_router_arithmetic),
                    std::move(geometry), PreparedWeightRepresentationContract::operandPrecision(
                        role, tensor.quant_type, tensor.name, profile.architecture,
                        debugEnv().gemm.gdn_projection_arithmetic, debugEnv().gemm.moe_router_arithmetic)};
            };

            for (int layer = predictor_first; layer <= predictor_last; ++layer)
            {
                for (const size_t tensor_index : model.layerTensorIndices(layer))
                {
                    const auto view = model.classifiedTensor(tensor_index);
                    const auto &tensor = view.tensor();
                    const auto role = view.role();
                    if (planningOrdinaryWeightKind(role) == PlanningOrdinaryWeightKind::ExternalLookup) continue;
                    if (isRoutedExpertRole(role))
                    {
                        if (!routed) continue;
                        if (profile.expert_count <= 0 || profile.expert_used_count <= 0 ||
                            profile.expert_used_count > profile.expert_count)
                            throw std::invalid_argument("MTP routed work has invalid top-k geometry");
                        const size_t slot = role == WeightRole::MoEExpertGate ? 0 :
                            role == WeightRole::MoEExpertUp ? 1 : 2;
                        auto &entry = experts[layer][slot];
                        if (entry) throw std::invalid_argument("Duplicate MTP routed projection: " + tensor.name);
                        entry = operand(view, role, true, 1);
                        requireMatrix(*entry);
                        if (!predictor_overlay)
                        {
                            const auto local = sharded.resolve(view).matrix();
                            if (!local) throw std::invalid_argument("MTP routed source has no participant geometry");
                            ordinary_expert_counts.emplace(layer, local->instances);
                        }
                        continue;
                    }
                    if (!head) continue;
                    const bool shared_fragment = !sidecar_replicated &&
                        device.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded &&
                        (role == WeightRole::SharedExpertGate || role == WeightRole::SharedExpertUp ||
                         role == WeightRole::SharedExpertDown);
                    const bool complete = full_dense && !shared_fragment;
                    work.ordinary.push_back(classify(operand(view, role, complete)));
                }
            }
            if (head)
            {
                for (const size_t tensor_index : model.globalTensorIndices())
                {
                    const auto view = model.classifiedTensor(tensor_index);
                    const auto role = view.role();
                    if (role == WeightRole::OutputNorm || role == WeightRole::LMHead)
                        work.ordinary.push_back(classify(operand(view, role, role == WeightRole::LMHead ? full_head : full_dense)));
                }
                if (!explicit_head)
                {
                    if (!embedding)
                        throw std::invalid_argument("MTP draft output has neither explicit nor tied source weights");
                    work.ordinary.push_back(classify(operand(model.classifiedTensor(*embedding), WeightRole::LMHead, full_head)));
                }
            }
            for (auto &[layer, triplet] : experts)
            {
                if (!triplet[0] && profile.architecture == "nemochonk" && triplet[1])
                    triplet[0] = triplet[1];
                if (!triplet[0] || !triplet[1] || !triplet[2])
                    throw std::invalid_argument("Incomplete MTP routed FFN at layer " + std::to_string(layer));
                const auto &gate = *triplet[0]->geometry.matrix();
                const auto &up = *triplet[1]->geometry.matrix();
                const auto &down = *triplet[2]->geometry.matrix();
                if (gate != up || gate.rows != down.columns || gate.columns != down.rows)
                    throw std::invalid_argument("Incompatible MTP routed FFN projection geometry at layer " + std::to_string(layer));
                auto &routed_work = work.routed.emplace_back(layer, profile.expert_count, profile.expert_used_count,
                    std::array{std::move(*triplet[0]), std::move(*triplet[1]), std::move(*triplet[2])});
                const auto layer_overlay = candidate.expertLayer(layer);
                const auto layer_participants = layer_overlay
                    ? MoEOverlayCapacityAdmission::boundParticipants(layer_overlay->placement)
                    : std::vector<MoEOverlayBoundTierParticipant>{};
                routed_work.execution_shares = executionShares(candidate, device, layer_overlay, layer_participants, layer,
                    profile.expert_count, layer_overlay ? 0 : ordinary_expert_counts.at(layer),
                    PlanningMainForwardPhase::Decode, routed_work.projection_ownership, routed_work.shard_work);
                const auto *ownership = device.weight_residency.projectionOwnership();
                if (device.routed_compute_policy == RoutedExpertComputePolicy::GateUpOwnedDownColumns)
                {
                    const auto endpoint = std::find_if(layer_participants.begin(), layer_participants.end(), [&](const auto &entry) {
                        return entry.world_rank == device.world_rank && entry.device == device.device;
                    });
                    if (endpoint != layer_participants.end() && layer_overlay)
                    {
                        const auto &plan = layer_overlay->placement;
                        const auto &tier = plan.routed_tiers.at(endpoint->tier_index);
                        const auto domain = std::find_if(plan.domains.begin(), plan.domains.end(),
                            [&](const auto &entry) { return entry.name == tier.domain; });
                        if (domain != plan.domains.end())
                            routed_work.projection_ownership = MoEExpertProjectionOwnership::gateUpOwnedDownColumns(
                                {profile.expert_count, static_cast<int>(gate.columns), static_cast<int>(gate.rows)},
                                endpoint->domain_participant_index, static_cast<int>(domain->participants.size()));
                    }
                }
                if (routed_work.projection_ownership)
                {
                    if (ownership && *ownership != *routed_work.projection_ownership)
                        throw std::logic_error("MTP projection work and explicit prepared residency disagree");
                    for (auto role : {WeightRole::MoEExpertGate, WeightRole::MoEExpertUp, WeightRole::MoEExpertDown})
                        (void)routed_work.projectionMatrix(role);
                }
            }
            result.push_back(std::move(work));
        }
        return result;
    }
}
