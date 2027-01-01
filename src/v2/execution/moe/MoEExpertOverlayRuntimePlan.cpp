/**
 * @file MoEExpertOverlayRuntimePlan.cpp
 * @brief Resolves configured expert-overlay domains into rank-local runtime descriptors.
 *
 * A global device address identifies where a participant belongs in the
 * cluster, while the resolved MPI rank binding identifies which process owns
 * that participant during this invocation.  This translation deliberately
 * keeps those two concerns separate: inventory binding replaces the
 * configuration wildcard host with the real host name, and rank ownership is
 * the only authoritative answer to whether this process may use a local
 * DeviceId.
 */

#include "MoEExpertOverlayRuntimePlan.h"
#include "config/CollectiveBackendType.h"
#include "utils/Logger.h"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>

namespace llaminar2
{
    namespace
    {
        std::string formatValidationErrors(const MoERoutedExpertPlacementValidationResult &validation)
        {
            std::ostringstream message;
            message << "Invalid MoE expert overlay runtime plan:";
            for (const auto &error : validation.errors)
                message << "\n - " << error;
            return message.str();
        }

        /**
         * @brief Resolve the MPI process that owns one domain participant.
         *
         * A rank-local domain deliberately stores one `owner_rank` for the
         * complete device pool and omits `world_ranks`; all participants in
         * that pool therefore inherit the same owner.  Single-participant
         * domains use the same compact representation.  NodeTP domains keep
         * an explicit participant-indexed rank vector because their devices
         * may span processes.
         */
        int participantRankFor(
            const RoutedExpertDomain &domain,
            size_t participant_index,
            int current_world_rank)
        {
            if (participant_index < domain.world_ranks.size())
                return domain.world_ranks[participant_index];
            if (domain.scope == ExecutionDomainScope::NODE_LOCAL ||
                domain.scope == ExecutionDomainScope::GLOBAL)
                return static_cast<int>(participant_index);
            if (domain.owner_rank >= 0)
                return domain.owner_rank;
            return current_world_rank;
        }

        /** @brief Return whether participantRankFor() used configured ownership. */
        bool participantRankKnown(const RoutedExpertDomain &domain, size_t participant_index)
        {
            return participant_index < domain.world_ranks.size() ||
                   domain.scope == ExecutionDomainScope::NODE_LOCAL ||
                   domain.scope == ExecutionDomainScope::GLOBAL ||
                   domain.owner_rank >= 0;
        }

        std::string describeDomainPrimary(const MoEOverlayRuntimeDomain &domain)
        {
            std::ostringstream message;
            message << "domain '" << domain.name << "' primary participant "
                    << domain.primary_participant.toShortString();
            if (domain.primary_device.is_valid())
                message << " (" << domain.primary_device.to_string() << ")";
            if (domain.primary_world_rank_known)
                message << " rank=" << domain.primary_world_rank;
            return message.str();
        }

        bool isCpuNodeLocalFallbackDomain(const MoEOverlayRuntimeDomain &domain)
        {
            if (domain.scope != ExecutionDomainScope::NODE_LOCAL || domain.participants.empty())
                return false;
            return std::all_of(domain.participants.begin(), domain.participants.end(),
                               [](const auto &participant)
                               {
                                   return participant.address.isCPU();
                               });
        }

        bool isCpuGlobalContinuationDomain(const MoEOverlayRuntimeDomain &domain)
        {
            if (!domain.is_continuation_domain ||
                domain.scope != ExecutionDomainScope::GLOBAL ||
                domain.participants.empty())
                return false;
            return std::all_of(domain.participants.begin(), domain.participants.end(),
                               [](const auto &participant)
                               {
                                   return participant.address.isCPU();
                               });
        }

        bool isAcceleratorLocalTPTensorShardedDomain(const MoEOverlayRuntimeDomain &domain)
        {
            if (domain.scope != ExecutionDomainScope::RANK_LOCAL ||
                domain.routed_compute_policy != RoutedExpertComputePolicy::TensorSharded ||
                domain.participants.empty())
            {
                return false;
            }

            return std::all_of(domain.participants.begin(), domain.participants.end(),
                               [](const auto &participant)
                               {
                                   return participant.address.isGPU() &&
                                          participant.locally_addressable &&
                                          participant.local_device.is_gpu();
                               });
        }

        /** @brief Dense continuation topology is independent of which projections follow owners. */
        bool isLocalTPOwnerAssignedDomain(const MoEOverlayRuntimeDomain &domain)
        {
            if (domain.scope != ExecutionDomainScope::RANK_LOCAL ||
                (domain.routed_compute_policy != RoutedExpertComputePolicy::Apportioned &&
                 domain.routed_compute_policy != RoutedExpertComputePolicy::GateUpOwnedDownColumns) ||
                domain.participants.size() < 2)
            {
                return false;
            }

            return std::all_of(domain.participants.begin(), domain.participants.end(),
                               [](const auto &participant)
                               {
                                   return participant.locally_addressable &&
                                          participant.local_device.is_valid();
                               });
        }

        /**
         * @brief Return whether every LocalTP participant owns every routed expert.
         *
         * Replicated routed compute needs no routed-output collective: each
         * participant independently produces the complete expert result. The
         * runtime plan still has to preserve all participants so the graph
         * builder can bind the correct device-local prepared-weight registry
         * on every symmetric graph.
         */
        bool isLocalTPReplicatedDomain(
            const MoEOverlayRuntimeDomain &domain)
        {
            if (domain.scope != ExecutionDomainScope::RANK_LOCAL ||
                domain.routed_compute_policy !=
                    RoutedExpertComputePolicy::Replicated ||
                domain.participants.size() < 2)
            {
                return false;
            }

            return std::all_of(
                domain.participants.begin(),
                domain.participants.end(),
                [](const auto &participant)
                {
                    return participant.locally_addressable &&
                           participant.local_device.is_valid();
                });
        }

        /**
         * @brief Return whether one remote MPI rank can host the whole domain.
         *
         * The continuation rank does not locally address these devices, but
         * the participant runner on their owning rank does. Rank-batched sparse
         * dispatch is the domain-scoped executor in this case, so reporting the
         * topology as pending would contradict the installed production path.
         */
        bool isRemoteRankBatchApportionedDomain(
            const MoEOverlayRuntimeDomain &domain)
        {
            if (domain.routed_compute_policy !=
                    RoutedExpertComputePolicy::Apportioned ||
                domain.participants.size() < 2)
            {
                return false;
            }
            const int owner_rank =
                domain.participants.front().world_rank;
            return owner_rank >= 0 &&
                   std::all_of(
                       domain.participants.begin(),
                       domain.participants.end(),
                       [owner_rank](const auto &participant)
                       {
                           return participant.world_rank_known &&
                                  participant.world_rank == owner_rank;
                       });
        }

        /**
         * @brief Existing dense continuation shapes admitted by the graph factory.
         *
         * This is not a routed-domain capability catalog. Sparse execution
         * routes to each participant's owning rank independently and does not
         * need to instantiate one of these dense continuation helpers.
         */
        bool hasContinuationCollectiveRuntime(const MoEOverlayRuntimeDomain &domain)
        {
            return isCpuNodeLocalFallbackDomain(domain) ||
                   isCpuGlobalContinuationDomain(domain) ||
                   isAcceleratorLocalTPTensorShardedDomain(domain) ||
                   isLocalTPOwnerAssignedDomain(domain) ||
                   isLocalTPReplicatedDomain(domain) ||
                   isRemoteRankBatchApportionedDomain(domain);
        }

        std::string sanitizeDomainToken(std::string value)
        {
            for (char &ch : value)
            {
                if (!std::isalnum(static_cast<unsigned char>(ch)))
                    ch = '_';
            }
            return value;
        }

        std::string routedRebalanceDomainId(const std::string &domain_name)
        {
            return "overlay_routed_" + sanitizeDomainToken(domain_name);
        }

        void validateRootDomainReachable(
            const MoEOverlayRuntimeDomain &domain,
            const char *field_name,
            int current_world_rank)
        {
            if (domain.local_reachable_for_mvp)
                return;

            std::ostringstream message;
            message << "MoE expert overlay " << field_name << " domain '" << domain.name
                    << "' is not locally reachable for the current DeviceGraphExecutor MVP: "
                    << describeDomainPrimary(domain)
                    << "; current_rank=" << current_world_rank
                    << ", primary_is_local=" << (domain.primary_is_local ? "true" : "false")
                    << ", primary_owned_by_current_rank="
                    << (domain.primary_owned_by_current_rank ? "true" : "false");
            throw std::runtime_error(message.str());
        }

        /**
         * @brief Project one configured domain into exact rank-local addresses.
         * @param domain Validated policy and participant ownership bindings.
         * @param current_world_rank Observer whose local DeviceIds are resolved.
         * @return Complete geometry without allocating or asserting readiness
         *         of any collective/executor; graph admission owns that work.
         */
        MoEOverlayRuntimeDomain resolveDomain(
            const RoutedExpertDomain &domain,
            int current_world_rank)
        {
            const auto canonical = domain.toExecutionDomainDefinition();
            MoEOverlayRuntimeDomain resolved;
            resolved.name = canonical.name;
            resolved.scope = domain.scope;
            resolved.backend = canonical.backend;
            resolved.routed_compute_policy = domain.routed_compute_policy;
            resolved.routed_phase_policy = domain.routed_phase_policy;
            resolved.routed_decode_assignment_policy =
                domain.routed_decode_assignment_policy;
            resolved.routed_prefill_assignment_policy =
                domain.routed_prefill_assignment_policy;
            resolved.owner_rank = canonical.owner_rank.value_or(-1);

            resolved.participants.reserve(canonical.participants.size());
            for (size_t index = 0; index < canonical.participants.size(); ++index)
            {
                MoEOverlayDomainParticipant participant;
                participant.address = canonical.participants[index];
                participant.participant_index = static_cast<int>(index);
                participant.world_rank = participantRankFor(domain, index, current_world_rank);
                participant.world_rank_known = participantRankKnown(domain, index);
                // participantRankFor() deliberately assigns an unbound local
                // domain to the current process, preserving the single-rank
                // configuration contract.  A host-qualified address without a
                // rank proof remains non-local below, so that convenience does
                // not make an explicitly remote device usable.
                participant.owned_by_current_rank = participant.world_rank == current_world_rank;

                // Inventory binding replaces the user-facing "localhost"
                // wildcard with the concrete host name.  It must not turn a
                // participant owned by this MPI process into a remote one:
                // the resolved rank is the process-local authority.  An
                // unbound single-process plan retains the legacy localhost
                // interpretation because it has no rank ownership proof.
                participant.locally_addressable =
                    (participant.world_rank_known && participant.owned_by_current_rank) ||
                    (!participant.world_rank_known && participant.address.isLocal());
                participant.local_device = participant.locally_addressable
                                               ? participant.address.toLocalDeviceId()
                                               : DeviceId::invalid();
                resolved.participants.push_back(participant);
            }

            if (!resolved.participants.empty())
            {
                const auto &primary = resolved.participants.front();
                resolved.primary_participant = primary.address;
                resolved.primary_device = primary.local_device;
                resolved.primary_world_rank = primary.world_rank;
                resolved.primary_world_rank_known = primary.world_rank_known;
                resolved.primary_is_local = primary.locally_addressable && primary.local_device.is_valid();
                resolved.primary_owned_by_current_rank = primary.owned_by_current_rank;
                resolved.local_reachable_for_mvp = resolved.primary_is_local && resolved.primary_owned_by_current_rank;
            }

            return resolved;
        }
    } // namespace

    void MoEOverlayRuntimeDomain::validateContinuationCollectiveRuntime() const
    {
        // Keep the previous continuation admission restriction, but evaluate
        // it only for that role. Descriptor resolution cannot announce that a
        // sparse expert follower lacks a dense TP implementation it never uses.
        if (participants.size() > 1 && !hasContinuationCollectiveRuntime(*this))
        {
            throw std::runtime_error(
                "MoE expert overlay continuation domain '" + name +
                "' has multiple participants but no graph-native collective runtime: scope=" +
                executionDomainScopeToString(scope) + ", expert_compute=" +
                routedExpertComputePolicyToString(routed_compute_policy));
        }
    }

    MoEExpertOverlayRuntimePlan::MoEExpertOverlayRuntimePlan(
        std::shared_ptr<const MoERoutedExpertPlacementPlan> source_plan,
        int current_world_rank,
        std::vector<MoEOverlayRuntimeDomain> domains,
        std::vector<MoEOverlayRuntimeTier> routed_tiers)
        : source_plan_(std::move(source_plan)),
          current_world_rank_(current_world_rank),
          domains_(std::move(domains)),
          routed_tiers_(std::move(routed_tiers))
    {
        if (!source_plan_)
            throw std::invalid_argument("MoEExpertOverlayRuntimePlan requires a source plan");

        for (size_t index = 0; index < domains_.size(); ++index)
        {
            auto inserted = domains_by_name_.emplace(domains_[index].name, index).second;
            if (!inserted)
                throw std::invalid_argument("duplicate resolved MoE expert overlay domain: " + domains_[index].name);
        }
    }

    const MoEOverlayRuntimeDomain *MoEExpertOverlayRuntimePlan::domainForName(
        const std::string &domain_name) const
    {
        auto it = domains_by_name_.find(domain_name);
        if (it == domains_by_name_.end())
            return nullptr;
        return &domains_[it->second];
    }

    const MoEOverlayRuntimeDomain &MoEExpertOverlayRuntimePlan::requireDomain(
        const std::string &domain_name,
        const char *context) const
    {
        if (const auto *domain = domainForName(domain_name))
            return *domain;
        throw std::runtime_error(std::string("MoE expert overlay ") + context +
                                 " references unknown resolved domain '" + domain_name + "'");
    }

    const MoEOverlayRuntimeDomain &MoEExpertOverlayRuntimePlan::continuationDomain() const
    {
        return requireDomain(source_plan_->continuation_domain, "continuation_domain");
    }

    const MoEOverlayRuntimeDomain &MoEExpertOverlayRuntimePlan::sharedExpertDomain() const
    {
        return requireDomain(source_plan_->shared_expert_domain, "shared_expert_domain");
    }

    const MoEOverlayRuntimeDomain &MoEExpertOverlayRuntimePlan::domainForTier(size_t tier_index) const
    {
        if (tier_index >= routed_tiers_.size())
        {
            throw std::out_of_range("MoE expert overlay tier index out of range: " +
                                    std::to_string(tier_index));
        }
        return requireDomain(routed_tiers_[tier_index].domain_name, "routed tier");
    }

    DeviceId MoEExpertOverlayRuntimePlan::continuationDevice() const
    {
        return continuationDomain().primary_device;
    }

    DeviceId MoEExpertOverlayRuntimePlan::primaryDeviceForDomain(
        const std::string &domain_name) const
    {
        return requireDomain(domain_name, "domain").primary_device;
    }

    DeviceId MoEExpertOverlayRuntimePlan::sharedExpertDeviceForMVP(int layer_idx) const
    {
        const auto &domain = sharedExpertDomain();
        if (!domain.local_reachable_for_mvp)
        {
            std::ostringstream message;
            message << "MoE expert overlay shared_expert_domain '" << domain.name << "'";
            if (layer_idx >= 0)
                message << " for layer " << layer_idx;
            message << " resolves to unreachable " << describeDomainPrimary(domain)
                    << "; current DeviceGraphExecutor overlay lowering supports only local primary participants owned by this rank";
            throw std::runtime_error(message.str());
        }
        return domain.primary_device;
    }

    DeviceId MoEExpertOverlayRuntimePlan::tierDeviceForMVP(size_t tier_index, int layer_idx) const
    {
        const auto &domain = domainForTier(tier_index);
        if (!domain.local_reachable_for_mvp)
        {
            std::ostringstream message;
            message << "MoE expert overlay tier " << tier_index;
            if (tier_index < routed_tiers_.size() && !routed_tiers_[tier_index].tier.name.empty())
                message << " ('" << routed_tiers_[tier_index].tier.name << "')";
            if (layer_idx >= 0)
                message << " for layer " << layer_idx;
            message << " resolves to unreachable " << describeDomainPrimary(domain)
                    << "; current DeviceGraphExecutor overlay lowering supports only local primary participants owned by this rank";
            throw std::runtime_error(message.str());
        }
        return domain.primary_device;
    }

    std::string MoEExpertOverlayRuntimePlan::diagnostics() const
    {
        std::ostringstream out;
        out << "MoE expert overlay runtime plan: current_rank=" << current_world_rank_
            << " continuation_domain=" << source_plan_->continuation_domain
            << " continuation_device=" << continuationDevice().to_string()
            << " base_model_domain=" << source_plan_->effectiveBaseModelDomain()
            << " shared_expert_domain=" << source_plan_->shared_expert_domain;

        for (const auto &domain : domains_)
        {
            out << "\n  domain " << domain.name
                << ": scope=" << executionDomainScopeToString(domain.scope)
                << " backend=" << collectiveBackendTypeToString(domain.backend)
                << " expert_compute="
                << routedExpertComputePolicyToString(domain.routed_compute_policy)
                << " expert_phase="
                << routedExpertPhasePolicyToString(domain.routed_phase_policy)
                << " expert_decode_assignment="
                << routedExpertAssignmentPolicyToString(
                       domain.routed_decode_assignment_policy)
                << " expert_prefill_assignment="
                << routedExpertAssignmentPolicyToString(
                       domain.routed_prefill_assignment_policy)
                << " participants=" << domain.participants.size()
                << " primary=" << domain.primary_participant.toShortString()
                << " primary_device=" << domain.primary_device.to_string()
                << " owner_rank=" << domain.owner_rank
                << " primary_rank=";
            if (domain.primary_world_rank_known)
                out << domain.primary_world_rank;
            else
                out << "current";
            out << " local_reachable_for_mvp=" << (domain.local_reachable_for_mvp ? "true" : "false")
                << " routed_rebalance="
                << (domain.routed_rebalance_controller_eligible ? domain.rebalance_domain_id : "not_applicable");
        }

        for (const auto &tier : routed_tiers_)
        {
            out << "\n  tier[" << tier.tier_index << "] " << tier.tier.name
                << ": domain=" << tier.domain_name
                << " primary_device=" << tier.primary_device.to_string()
                << " fallback=" << (tier.tier.fallback ? "true" : "false");
        }
        return out.str();
    }

    std::shared_ptr<MoEExpertOverlayRuntimePlan> resolveMoEExpertOverlayRuntimePlan(
        std::shared_ptr<const MoERoutedExpertPlacementPlan> plan,
        const MoEExpertOverlayRuntimeResolverOptions &options)
    {
        if (!plan || !plan->usesExpertOverlayAuthority())
            return nullptr;

        const auto validation = validateMoERoutedExpertPlacementPlan(*plan);
        if (!validation.ok())
            throw std::invalid_argument(formatValidationErrors(validation));

        std::vector<MoEOverlayRuntimeDomain> domains;
        domains.reserve(plan->dense_domains.size() + plan->domains.size());
        auto addDomainIfAbsent = [&](const RoutedExpertDomain &domain)
        {
            const auto exists = std::any_of(domains.begin(), domains.end(), [&](const auto &resolved)
                                            { return resolved.name == domain.name; });
            if (!exists)
                domains.push_back(resolveDomain(domain, options.current_world_rank));
        };
        for (const auto &domain : plan->dense_domains)
            addDomainIfAbsent(RoutedExpertDomain::fromExecutionDomainDefinition(domain));
        for (const auto &domain : plan->domains)
            addDomainIfAbsent(domain);

        std::unordered_map<std::string, const MoEOverlayRuntimeDomain *> domains_by_name;
        for (const auto &domain : domains)
            domains_by_name.emplace(domain.name, &domain);

        auto requireResolvedDomain = [&](const std::string &domain_name, const char *field_name) -> const MoEOverlayRuntimeDomain &
        {
            auto it = domains_by_name.find(domain_name);
            if (it == domains_by_name.end())
                throw std::runtime_error(std::string("MoE expert overlay ") + field_name +
                                         " references unknown domain '" + domain_name + "'");
            return *it->second;
        };

        const auto &continuation_domain = requireResolvedDomain(plan->continuation_domain, "continuation_domain");
        const auto &shared_domain = requireResolvedDomain(plan->shared_expert_domain, "shared_expert_domain");
        for (auto &domain : domains)
        {
            if (domain.name == plan->continuation_domain)
                domain.is_continuation_domain = true;
        }
        if (options.validate_mvp_root_reachability)
        {
            validateRootDomainReachable(continuation_domain, "continuation", options.current_world_rank);
            validateRootDomainReachable(shared_domain, "shared expert", options.current_world_rank);
        }

        std::vector<MoEOverlayRuntimeTier> routed_tiers;
        routed_tiers.reserve(plan->routed_tiers.size());
        for (size_t tier_index = 0; tier_index < plan->routed_tiers.size(); ++tier_index)
        {
            const auto &tier = plan->routed_tiers[tier_index];
            const auto &domain = requireResolvedDomain(tier.domain, "routed tier");

            MoEOverlayRuntimeTier resolved_tier;
            resolved_tier.tier_index = static_cast<int>(tier_index);
            resolved_tier.tier = tier;
            resolved_tier.domain_name = tier.domain;
            resolved_tier.primary_device = domain.primary_device;
            resolved_tier.local_reachable_for_mvp = domain.local_reachable_for_mvp;
            routed_tiers.push_back(std::move(resolved_tier));

            auto domain_it = std::find_if(domains.begin(), domains.end(),
                                          [&](const auto &resolved_domain)
                                          {
                                              return resolved_domain.name == tier.domain;
                                          });
            if (domain_it != domains.end())
            {
                ++domain_it->routed_tier_count;
                domain_it->routed_rebalance_controller_eligible = true;
                domain_it->rebalance_domain_id = routedRebalanceDomainId(domain_it->name);
            }
        }

        auto runtime_plan = std::make_shared<MoEExpertOverlayRuntimePlan>(
            std::move(plan), options.current_world_rank, std::move(domains), std::move(routed_tiers));

        // Automatic admission revisits this geometry for many candidates.
        // Keep participant details at TRACE; the selected orchestration
        // reports lifecycle summaries through its owning runner.
        LOG_TRACE("[MoEExpertOverlayRuntimePlan] Resolved overlay topology: continuation_domain="
                 << runtime_plan->sourcePlan().continuation_domain
                 << " continuation_device=" << runtime_plan->continuationDevice().to_string()
                 << " domains=" << runtime_plan->domains().size()
                 << " routed_tiers=" << runtime_plan->routedTiers().size());
        LOG_TRACE("[MoEExpertOverlayRuntimePlan] " << runtime_plan->diagnostics());
        return runtime_plan;
    }

} // namespace llaminar2
