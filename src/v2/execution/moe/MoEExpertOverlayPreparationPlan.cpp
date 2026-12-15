/**
 * @file MoEExpertOverlayPreparationPlan.cpp
 * @brief Builds rank-local, exact-expert preparation requests for ExpertOverlay.
 *
 * The immutable owner map describes every participant in the distributed
 * overlay, while a runtime plan marks only devices addressable by this MPI
 * process with a valid local DeviceId.  Preparation must apply the global
 * owner map before it narrows to those local devices; otherwise a rank with
 * one local CPU NodeTP endpoint would incorrectly prepare the other
 * endpoint's experts as well.
 * The same projection requests compile source loading and prepared engines;
 * graph runners must not independently apply whole-expert IDs to every role.
 * Empty joint targets borrow canonical source metadata while producing no
 * projection requests, loader work, packed tensors or prepared engines.
 */

#include "MoEExpertOverlayPreparationPlan.h"

#include "MoEExpertOverlayExecutionPlan.h"
#include "MoEExpertOwnerMap.h"
#include "loaders/IModelLoader.h"
#include "loaders/ModelLoader.h"
#include "MoEOverlayPhysicalResidencyFabric.h"

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace llaminar2
{
    struct MoEExpertOverlayPreparationPlan::QueryIndex
    {
        struct ParticipantLayerKey
        {
            int layer = -1;
            std::string domain_name;
            int participant_index = -1;
            int participant_world_rank = -1;
            DeviceId device = DeviceId::invalid();
            bool operator==(const ParticipantLayerKey &) const = default;
        };
        struct ParticipantLayerHash
        {
            std::size_t operator()(const ParticipantLayerKey &k) const noexcept
            {
                std::size_t h = std::hash<int>{}(k.layer);
                h ^= std::hash<std::string>{}(k.domain_name) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                h ^= std::hash<int>{}(k.participant_index) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                h ^= std::hash<int>{}(k.participant_world_rank) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                h ^= std::hash<DeviceId>{}(k.device) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                return h;
            }
        };
        struct ShardSourceEntry
        {
            std::shared_ptr<const ExpertShardSourceSelection> selected;
            bool invalid = false;
        };
        struct OwnershipEntry
        {
            std::optional<MoEExpertProjectionOwnership> ownership;
            bool invalid = false;
        };
        struct DeviceLayerExpertRoleKey
        {
            DeviceId device = DeviceId::invalid();
            int layer = -1;
            int expert_id = -1;
            int role = 0;
            bool operator==(const DeviceLayerExpertRoleKey &) const = default;
        };
        struct DeviceLayerExpertRoleHash
        {
            std::size_t operator()(const DeviceLayerExpertRoleKey &k) const noexcept
            {
                std::size_t h = std::hash<DeviceId>{}(k.device);
                h ^= (static_cast<std::size_t>(k.layer) << 20) ^ (static_cast<std::size_t>(k.expert_id) << 3) ^
                     static_cast<std::size_t>(k.role);
                return h * 0x9e3779b97f4a7c15ULL;
            }
        };
        struct ParticipantRequestKey
        {
            std::string domain_name;
            DeviceId device = DeviceId::invalid();
            int participant_world_rank = -1;
            int participant_index = -1;
            int layer = -1;
            int expert_id = -1;
            int role = 0;
            bool operator==(const ParticipantRequestKey &) const = default;
        };
        struct ParticipantRequestHash
        {
            std::size_t operator()(const ParticipantRequestKey &k) const noexcept
            {
                std::size_t h = std::hash<std::string>{}(k.domain_name);
                h ^= std::hash<DeviceId>{}(k.device) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                h ^= (static_cast<std::size_t>(k.participant_world_rank) << 40) ^
                     (static_cast<std::size_t>(k.participant_index) << 28) ^
                     (static_cast<std::size_t>(k.layer) << 16) ^
                     (static_cast<std::size_t>(k.expert_id) << 3) ^
                     static_cast<std::size_t>(k.role);
                return h;
            }
        };
        struct DeviceLayerRoleKey
        {
            DeviceId device = DeviceId::invalid();
            int layer = -1;
            int role = 0;
            bool operator==(const DeviceLayerRoleKey &) const = default;
        };
        struct DeviceLayerRoleHash
        {
            std::size_t operator()(const DeviceLayerRoleKey &k) const noexcept
            {
                std::size_t h = std::hash<DeviceId>{}(k.device);
                h ^= (static_cast<std::size_t>(k.layer) << 3) ^ static_cast<std::size_t>(k.role);
                return h * 0x9e3779b97f4a7c15ULL;
            }
        };
        struct DeviceLayerRoleLists
        {
            std::vector<std::string> domains;
            std::vector<int> experts;
        };
        struct DomainDeviceLayerRoleKey
        {
            std::string domain_name;
            DeviceId device = DeviceId::invalid();
            int layer = -1;
            int role = 0;
            bool operator==(const DomainDeviceLayerRoleKey &) const = default;
        };
        struct DomainDeviceLayerRoleHash
        {
            std::size_t operator()(const DomainDeviceLayerRoleKey &k) const noexcept
            {
                std::size_t h = std::hash<std::string>{}(k.domain_name);
                h ^= std::hash<DeviceId>{}(k.device) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                h ^= (static_cast<std::size_t>(k.layer) << 3) ^ static_cast<std::size_t>(k.role);
                return h;
            }
        };

        std::unordered_map<ParticipantLayerKey, ShardSourceEntry, ParticipantLayerHash> shard_sources;
        std::unordered_map<ParticipantLayerKey, OwnershipEntry, ParticipantLayerHash> projection_ownerships;
        std::unordered_map<DeviceLayerExpertRoleKey, std::size_t, DeviceLayerExpertRoleHash> request_by_dler;
        std::unordered_map<ParticipantRequestKey, std::size_t, ParticipantRequestHash> request_by_participant;
        std::unordered_map<DeviceLayerRoleKey, DeviceLayerRoleLists, DeviceLayerRoleHash> lists_by_dlr;
        std::unordered_map<DomainDeviceLayerRoleKey, std::vector<int>, DomainDeviceLayerRoleHash> experts_by_ddlr;
        std::vector<DeviceId> accelerator_devices;
        std::set<DeviceId> present_devices;
        bool has_accelerator = false;
        bool has_cpu = false;
    };

    void MoEExpertOverlayPreparationPlan::rebuildQueryIndex()
    {
        auto idx = std::make_shared<QueryIndex>();
        idx->request_by_dler.reserve(requests_.size());
        idx->request_by_participant.reserve(requests_.size());
        std::set<DeviceId> accel_set;
        for (std::size_t i = 0; i < requests_.size(); ++i)
        {
            const auto &req = requests_[i];
            const int role_i = static_cast<int>(req.role);
            idx->present_devices.insert(req.device);
            if (req.device.is_gpu())
            {
                idx->has_accelerator = true;
                accel_set.insert(req.device);
            }
            if (req.device.is_cpu())
                idx->has_cpu = true;

            QueryIndex::ParticipantLayerKey pl_key{
                req.layer, req.domain_name, req.participant_index, req.participant_world_rank, req.device};
            {
                auto &entry = idx->shard_sources[pl_key];
                if (!entry.invalid)
                {
                    if (!req.joint_source)
                    {
                        entry.invalid = true;
                    }
                    else if (!entry.selected)
                    {
                        entry.selected = req.joint_source;
                    }
                    else if (entry.selected != req.joint_source && *entry.selected != *req.joint_source)
                    {
                        entry.invalid = true;
                    }
                }
            }
            {
                auto &entry = idx->projection_ownerships[pl_key];
                if (!entry.invalid)
                {
                    if (!req.projection_ownership ||
                        (req.projection_ownership->hasMovableProjectionSet() &&
                         req.projection_ownership->movableProjections() != DeviceMoEProjectionSet::GateUp))
                    {
                        entry.invalid = true;
                    }
                    else if (!entry.ownership)
                    {
                        entry.ownership = req.projection_ownership;
                    }
                    else if (*entry.ownership != *req.projection_ownership)
                    {
                        entry.invalid = true;
                    }
                }
            }
            idx->request_by_dler.emplace(
                QueryIndex::DeviceLayerExpertRoleKey{req.device, req.layer, req.expert_id, role_i}, i);
            idx->request_by_participant.emplace(
                QueryIndex::ParticipantRequestKey{
                    req.domain_name, req.device, req.participant_world_rank,
                    req.participant_index, req.layer, req.expert_id, role_i}, i);
            auto &dlr = idx->lists_by_dlr[QueryIndex::DeviceLayerRoleKey{req.device, req.layer, role_i}];
            dlr.domains.push_back(req.domain_name);
            dlr.experts.push_back(req.expert_id);
            idx->experts_by_ddlr[QueryIndex::DomainDeviceLayerRoleKey{
                req.domain_name, req.device, req.layer, role_i}].push_back(req.expert_id);
        }
        for (auto &[_, lists] : idx->lists_by_dlr)
        {
            std::sort(lists.domains.begin(), lists.domains.end());
            lists.domains.erase(std::unique(lists.domains.begin(), lists.domains.end()), lists.domains.end());
            std::sort(lists.experts.begin(), lists.experts.end());
            lists.experts.erase(std::unique(lists.experts.begin(), lists.experts.end()), lists.experts.end());
        }
        for (auto &[_, experts] : idx->experts_by_ddlr)
        {
            std::sort(experts.begin(), experts.end());
            experts.erase(std::unique(experts.begin(), experts.end()), experts.end());
        }
        idx->accelerator_devices.assign(accel_set.begin(), accel_set.end());
        query_index_ = std::move(idx);
    }
    GPUPreparedWeightPoolLayout MoEExpertOverlayPreparationRequest::gpuPoolLayout() const
    {
        switch (residency_policy)
        {
        case RoutedExpertResidencyPolicy::Disabled:
        case RoutedExpertResidencyPolicy::StaticById:
            return projection_ownership && !projection_ownership->hasMovableProjectionSet()
                ? GPUPreparedWeightPoolLayout::SourceNative
                : GPUPreparedWeightPoolLayout::MigrationReusable;
        case RoutedExpertResidencyPolicy::HistogramTieredCache:
        case RoutedExpertResidencyPolicy::ExplicitMasks:
        case RoutedExpertResidencyPolicy::RoutedTierRebalanced:
            return GPUPreparedWeightPoolLayout::MigrationReusable;
        }
        throw std::invalid_argument("GPU expert preparation has an unknown residency policy");
    }

    namespace
    {
        /** @return Whether this original domain declares actual multi-rank CPU F fragments. */
        bool cpuJointDomain(const MoEOverlayRuntimeDomain& domain)
        {
            return domain.routed_compute_policy==RoutedExpertComputePolicy::TensorSharded &&
                domain.participants.size()>1 && std::any_of(domain.participants.begin(),domain.participants.end(),
                    [](const auto& member){return member.address.isCPU();});
        }

        /** @return Whether the authored tensor domain contains GPU expert fragments. */
        bool gpuTensorDomain(const MoEOverlayRuntimeDomain &domain)
        {
            return domain.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded &&
                std::any_of(domain.participants.begin(), domain.participants.end(),
                    [](const auto &member) { return member.address.isGPU(); });
        }

        const char *residencyPolicyName(RoutedExpertResidencyPolicy policy)
        {
            switch (policy)
            {
            case RoutedExpertResidencyPolicy::Disabled:
                return "Disabled";
            case RoutedExpertResidencyPolicy::StaticById:
                return "StaticById";
            case RoutedExpertResidencyPolicy::HistogramTieredCache:
                return "HistogramTieredCache";
            case RoutedExpertResidencyPolicy::ExplicitMasks:
                return "ExplicitMasks";
            case RoutedExpertResidencyPolicy::RoutedTierRebalanced:
                return "RoutedTierRebalanced";
            }
            return "Unknown";
        }

        MoEExpertOverlayDomainPreparationStats &statsFor(
            MoEExpertOverlayPreparationDiagnostics &diagnostics,
            const std::string &domain_name,
            DeviceId device,
            int participant_index,
            int participant_world_rank,
            bool participant_world_rank_known,
            int owner_world_rank,
            WeightResidencyCategory residency_category,
            RoutedExpertResidencyPolicy residency_policy)
        {
            auto it = std::find_if(diagnostics.domains.begin(), diagnostics.domains.end(),
                                   [&](const auto &stats)
                                   {
                                       return stats.domain_name == domain_name &&
                                              stats.device == device &&
                                              stats.participant_index == participant_index &&
                                              stats.participant_world_rank == participant_world_rank &&
                                              stats.residency_category == residency_category;
                                   });
            if (it != diagnostics.domains.end())
                return *it;

            MoEExpertOverlayDomainPreparationStats stats;
            stats.domain_name = domain_name;
            stats.device = device;
            stats.participant_index = participant_index;
            stats.participant_world_rank = participant_world_rank;
            stats.participant_world_rank_known = participant_world_rank_known;
            stats.owner_world_rank = owner_world_rank;
            stats.residency_category = residency_category;
            stats.residency_policy = residency_policy;
            stats.accelerator = device.is_gpu();
            diagnostics.domains.push_back(std::move(stats));
            return diagnostics.domains.back();
        }

        struct PreparationParticipant
        {
            DeviceId device = DeviceId::invalid();
            int participant_index = -1;
            int world_rank = -1;
            bool world_rank_known = false;
            int owner_rank = -1;
        };

        int effectiveParticipantRank(const MoEOverlayRuntimeDomain &domain, const MoEOverlayDomainParticipant &participant)
        {
            if (participant.world_rank_known)
                return participant.world_rank;
            if (domain.scope == ExecutionDomainScope::RANK_LOCAL && domain.owner_rank >= 0)
                return domain.owner_rank;
            if (domain.participants.size() == 1 && domain.owner_rank >= 0)
                return domain.owner_rank;
            return participant.world_rank;
        }

        bool effectiveParticipantRankKnown(const MoEOverlayRuntimeDomain &domain, const MoEOverlayDomainParticipant &participant)
        {
            return participant.world_rank_known ||
                   (domain.scope == ExecutionDomainScope::RANK_LOCAL && domain.owner_rank >= 0) ||
                   (domain.participants.size() == 1 && domain.owner_rank >= 0);
        }

        std::vector<PreparationParticipant> preparationParticipantsFor(const MoEOverlayRuntimeDomain &domain)
        {
            std::vector<PreparationParticipant> participants;
            for (const auto &participant : domain.participants)
            {
                if (!participant.local_device.is_valid())
                    continue;

                PreparationParticipant prepared;
                prepared.device = participant.local_device;
                prepared.participant_index = participant.participant_index;
                prepared.world_rank = effectiveParticipantRank(domain, participant);
                prepared.world_rank_known = effectiveParticipantRankKnown(domain, participant);
                prepared.owner_rank = domain.owner_rank;
                participants.push_back(prepared);
            }

            if (participants.empty() && domain.primary_device.is_valid())
            {
                PreparationParticipant prepared;
                prepared.device = domain.primary_device;
                prepared.participant_index = 0;
                prepared.world_rank = domain.primary_world_rank;
                prepared.world_rank_known = domain.primary_world_rank_known;
                prepared.owner_rank = domain.owner_rank;
                participants.push_back(prepared);
            }

            return participants;
        }

        /**
         * @brief Resolve the local preparation endpoint for one globally owned expert.
         *
         * The owner map is global, whereas only a subset of
         * `domain.participants` has a valid local DeviceId on this rank.  A
         * remote owner therefore produces no local request; it is not an error
         * and must never be mistaken for a single-participant local domain.
         *
         * @param domain Runtime description of the expert's execution domain.
         * @param owner_map Immutable global layer/expert ownership map.
         * @param current_world_rank MPI world rank making this preparation plan.
         * @param layer Canonical transformer layer containing the expert.
         * @param expert_id Logical routed-expert identifier within the layer.
         * @return Local endpoint requests, or an empty vector for a remote owner.
         * @throws std::runtime_error when a locally owned expert has no usable endpoint.
         */
        std::vector<PreparationParticipant> preparationParticipantsForExpert(
            const MoEOverlayRuntimeDomain &domain,
            const MoEExpertOwnerMap *owner_map,
            int current_world_rank,
            int layer,
            int expert_id)
        {
            auto participants = preparationParticipantsFor(domain);
            // `participants` is intentionally rank-local.  Do not use its
            // size to decide whether ownership is apportioned: a distributed
            // NodeTP domain can have one local endpoint and several
            // remote endpoints, all of which still divide the logical experts.
            if ((domain.routed_compute_policy != RoutedExpertComputePolicy::Apportioned &&
                 domain.routed_compute_policy != RoutedExpertComputePolicy::GateUpOwnedDownColumns) ||
                domain.participants.size() <= 1 ||
                owner_map == nullptr)
            {
                return participants;
            }

            const auto *owner = owner_map->ownerFor(layer, expert_id);
            if (!owner)
            {
                std::ostringstream message;
                message << "MoE expert overlay preparation plan could not resolve owner for layer "
                        << layer << " expert " << expert_id << " in domain " << domain.name;
                throw std::runtime_error(message.str());
            }

            participants.erase(
                std::remove_if(
                    participants.begin(),
                    participants.end(),
                    [&](const PreparationParticipant &participant)
                    {
                        return participant.participant_index != owner->domain_participant_index ||
                               participant.device != owner->device;
                    }),
                participants.end());

            if (participants.empty())
            {
                // A known owner on another rank is normal: this rank must not
                // materialize or repack its expert.  The matching remote graph
                // builds the request using the same immutable owner map.
                if (owner->owner_world_rank_known &&
                    owner->owner_world_rank != current_world_rank)
                {
                    return {};
                }

                std::ostringstream message;
                message << "MoE expert overlay preparation plan resolved owner participant "
                        << owner->domain_participant_index << " for layer " << layer
                        << " expert " << expert_id << " in domain " << domain.name
                        << " but that participant is not locally preparable";
                throw std::runtime_error(message.str());
            }

            return participants;
        }

        WeightResidencyCategory routedResidencyCategoryFor(const RoutedExpertTier &tier, DeviceId device)
        {
            if (tier.fallback || device.is_cpu())
                return WeightResidencyCategory::CpuFallbackExpert;
            return WeightResidencyCategory::AcceleratorRoutedExpert;
        }

        bool requestBelongsToRank(
            const MoEExpertOverlayPreparationRequest &request,
            const OverlayRankPlan &rank_plan)
        {
            if (!rank_plan.ownsDomain(request.domain_name))
                return false;

            if (request.participant_world_rank_known)
                return request.participant_world_rank == rank_plan.world_rank;

            return rank_plan.hasLocalDevice(request.device);
        }

        WeightResidencyCategory categoryForFilteredRank(
            const MoEExpertOverlayPreparationRequest &request,
            const OverlayRankPlan &rank_plan)
        {
            if (request.fallback && request.device.is_cpu() &&
                rank_plan.usesExpertTransactionFollower())
                return WeightResidencyCategory::WorkerFallbackExpert;
            return request.residency_category;
        }

        MoEExpertOverlayDomainPreparationStats &recordRequestStats(
            MoEExpertOverlayPreparationDiagnostics &diagnostics,
            const MoEExpertOverlayPreparationRequest &request)
        {
            auto &stats = statsFor(
                diagnostics,
                request.domain_name,
                request.device,
                request.participant_index,
                request.participant_world_rank,
                request.participant_world_rank_known,
                request.owner_world_rank,
                request.residency_category,
                request.residency_policy);
            stats.fallback = stats.fallback || request.fallback;
            stats.memory_budget_bytes = std::max(stats.memory_budget_bytes, request.memory_budget_bytes);
            ++stats.planned_engine_count;
            return stats;
        }

        void sortDiagnostics(MoEExpertOverlayPreparationDiagnostics &diagnostics)
        {
            std::sort(diagnostics.domains.begin(), diagnostics.domains.end(),
                      [](const auto &lhs, const auto &rhs)
                      {
                          if (lhs.domain_name != rhs.domain_name)
                              return lhs.domain_name < rhs.domain_name;
                          if (lhs.device != rhs.device)
                              return lhs.device < rhs.device;
                          if (lhs.participant_world_rank != rhs.participant_world_rank)
                              return lhs.participant_world_rank < rhs.participant_world_rank;
                          if (lhs.participant_index != rhs.participant_index)
                              return lhs.participant_index < rhs.participant_index;
                          return static_cast<int>(lhs.residency_category) < static_cast<int>(rhs.residency_category);
                      });
        }
    } // namespace

    const MoEExpertOverlayDomainPreparationStats *MoEExpertOverlayPreparationDiagnostics::domainStats(
        const std::string &domain_name,
        DeviceId device) const
    {
        auto it = std::find_if(domains.begin(), domains.end(),
                               [&](const auto &stats)
                               {
                                   return stats.domain_name == domain_name && stats.device == device;
                               });
        return it == domains.end() ? nullptr : &(*it);
    }

    const MoEExpertOverlayDomainPreparationStats *MoEExpertOverlayPreparationDiagnostics::domainStats(
        const std::string &domain_name,
        DeviceId device,
        int participant_world_rank,
        int participant_index) const
    {
        auto it = std::find_if(domains.begin(), domains.end(),
                               [&](const auto &stats)
                               {
                                   return stats.domain_name == domain_name &&
                                          stats.device == device &&
                                          stats.participant_world_rank == participant_world_rank &&
                                          stats.participant_index == participant_index;
                               });
        return it == domains.end() ? nullptr : &(*it);
    }

    std::string MoEExpertOverlayPreparationDiagnostics::render() const
    {
        std::ostringstream out;
        out << "MoE expert overlay preparation diagnostics:";
        if (domains.empty())
        {
            out << " no domains";
            return out.str();
        }

        size_t root_bytes = 0;
        size_t shared_bytes = 0;
        size_t accelerator_bytes = 0;
        size_t fallback_bytes = 0;
        size_t worker_bytes = 0;
        for (const auto &stats : domains)
        {
            switch (stats.residency_category)
            {
            case WeightResidencyCategory::RootNonExpert:
                root_bytes += stats.estimated_routed_bytes;
                break;
            case WeightResidencyCategory::SharedExpert:
                shared_bytes += stats.estimated_routed_bytes;
                break;
            case WeightResidencyCategory::AcceleratorRoutedExpert:
                accelerator_bytes += stats.estimated_routed_bytes;
                break;
            case WeightResidencyCategory::CpuFallbackExpert:
                fallback_bytes += stats.estimated_routed_bytes;
                break;
            case WeightResidencyCategory::WorkerFallbackExpert:
                worker_bytes += stats.estimated_routed_bytes;
                break;
            case WeightResidencyCategory::Unspecified:
                break;
            }
        }

        out << " memory_by_role{root=" << root_bytes
            << ", shared=" << shared_bytes
            << ", routed_tier=" << accelerator_bytes
            << ", fallback=" << fallback_bytes
            << ", worker=" << worker_bytes
            << "}";

        for (const auto &stats : domains)
        {
            out << "\n  domain " << stats.domain_name
                << " device=" << stats.device.to_string()
                << " participant=" << stats.participant_index
                << " rank=";
            if (stats.participant_world_rank_known)
                out << stats.participant_world_rank;
            else
                out << "unknown";
            out << " owner_rank=" << stats.owner_world_rank
                << " category=" << toString(stats.residency_category)
                << " residency=" << residencyPolicyName(stats.residency_policy)
                << " accelerator=" << (stats.accelerator ? "true" : "false")
                << " fallback=" << (stats.fallback ? "true" : "false")
                << " assigned_experts=" << stats.assigned_routed_experts
                << " planned_engines=" << stats.planned_engine_count
                << " estimated_routed_bytes=" << stats.estimated_routed_bytes
                << " memory_budget_bytes=" << stats.memory_budget_bytes;
        }
        return out.str();
    }

    MoEExpertProjectionOwnership MoEExpertOverlayPreparationPlan::requireProjectionOwnershipForParticipant(
        const MoEExpertOwnerParticipant &participant, int layer) const
    {
        if (layer < 0 || !participant.device.is_gpu() || participant.domain_participant_index < 0)
            throw std::invalid_argument("Projection layout requires an exact GPU participant/layer");
        const int rank = participant.world_rank_known ? participant.world_rank : -1;
        if (query_index_)
        {
            const auto it = query_index_->projection_ownerships.find(QueryIndex::ParticipantLayerKey{
                layer, participant.domain_name, participant.domain_participant_index, rank, participant.device});
            if (it == query_index_->projection_ownerships.end())
                throw std::invalid_argument("Projection preparation has no request for the exact participant/layer");
            if (it->second.invalid || !it->second.ownership)
                throw std::invalid_argument("Participant preparation does not declare one exact projection layout");
            return *it->second.ownership;
        }
        throw std::invalid_argument("Projection preparation has no request for the exact participant/layer");
    }

    MoEExpertOverlayPreparationPlan MoEExpertOverlayPreparationPlan::forOriginalSource(
        const MoEExpertOverlayRuntimePlan &runtime,const IModelLoader &loader,
        std::shared_ptr<const MoEExpertOverlayPreparationPlan> original,size_t estimated_bytes)
    {
        const auto &source=runtime.sourcePlan();
        const bool gpu_tensor = std::any_of(runtime.domains().begin(), runtime.domains().end(), gpuTensorDomain);
        if(!MoEExpertOwnerMap::usesCPUJointFragments(source) && !gpu_tensor)return build(runtime,loader,estimated_bytes);
        if(!original || !original->jointOwnerMap() || !original->original_source_plan_)
            throw std::invalid_argument("Joint fragment graph preparation requires its retained original source authority");
        const auto &authored=*original->original_source_plan_;
        if(authored.owner_order!=source.owner_order || authored.residency_policy!=source.residency_policy ||
            authored.first_model_layer!=source.first_model_layer || authored.domains.size()!=source.domains.size())
            throw std::invalid_argument("Joint fragment original preparation changed its source policy");
        // Validate the immutable policy declaration itself, not a second owner
        // map compiled from it. The retained original cohorts remain sole owners.
        for(size_t i=0;i<authored.domains.size();++i) {
            const auto &a=authored.domains[i];const auto &b=source.domains[i];
            if(std::tie(a.name,a.scope,a.backend,a.participants,a.world_ranks,a.owner_rank,
                a.routed_compute_policy,a.routed_phase_policy,a.routed_decode_assignment_policy,
                a.routed_prefill_assignment_policy,a.weights)!=
               std::tie(b.name,b.scope,b.backend,b.participants,b.world_ranks,b.owner_rank,
                b.routed_compute_policy,b.routed_phase_policy,b.routed_decode_assignment_policy,
                b.routed_prefill_assignment_policy,b.weights))
                throw std::invalid_argument("Joint fragment original preparation changed its source domain policy");
        }
        const auto *native_loader=dynamic_cast<const ModelLoader*>(&loader);
        if(!native_loader)throw std::invalid_argument("Joint fragment original preparation requires its genuine native loader");
        if(std::any_of(runtime.domains().begin(),runtime.domains().end(),[](const auto &domain){
            return domain.routed_compute_policy==RoutedExpertComputePolicy::GateUpOwnedDownColumns;}))
            throw std::invalid_argument("Joint fragment source cannot combine a separate GPU projection partition mode");
        const auto &owners=*original->jointOwnerMap();
        if(owners.participants()!=MoEExpertOwnerMap::declaredParticipants(source,{.reject_tensor_sharded_domains=false}))
            throw std::invalid_argument("Joint fragment original preparation changed its declared participants");
        size_t expected_rows=0;
        for(const auto &placement:source.placements) {
            const auto manifest=buildMoEOverlayLayerWeightManifestFromLoader(*native_loader,1,
                static_cast<int>(placement.routed_expert_tier.size()),placement.layer);
            expected_rows+=placement.routed_expert_tier.size();
            for(size_t expert=0;expert<placement.routed_expert_tier.size();++expert) {
                const auto *row=owners.placementFor(placement.layer,static_cast<int>(expert));
                const int tier=placement.routed_expert_tier[expert];
                if(!row || tier<0 || size_t(tier)>=source.routed_tiers.size() || row->tier_idx!=tier ||
                    row->tier_name!=source.routed_tiers[size_t(tier)].name || row->domain_name!=source.routed_tiers[size_t(tier)].domain)
                    throw std::invalid_argument("Joint fragment original preparation changed its original expert placement");
                if(row->shard_cohort && (manifest.size()!=1 || row->shard_cohort->source()!=manifest.front()))
                    throw std::invalid_argument("Joint fragment original preparation changed original native source geometry/format");
            }
        }
        if(owners.owners().size()!=expected_rows)
            throw std::invalid_argument("Joint fragment original preparation has foreign source layers or experts");
        for(const auto &request:original->requests())if(request.joint_source) {
            const auto *row=owners.placementFor(request.layer,request.expert_id);
            if(!row || !row->shard_cohort || request.joint_source->cohort()!=row->shard_cohort ||
                !request.joint_source->contains(request.expert_id))
                throw std::invalid_argument("Joint fragment preparation lost the exact original source/cohort");
        }
        return *original;
    }

    MoEExpertOverlayPreparationPlan MoEExpertOverlayPreparationPlan::build(
        const MoEExpertOverlayRuntimePlan &runtime_plan,
        size_t routed_expert_bytes_per_expert)
    {
        // This overload has no source directory and therefore cannot prove the
        // fixed down-slice geometry. Never prepare whole tensors for a plan that
        // resolved to projection ownership, whether by auto or an override.
        if (std::any_of(runtime_plan.domains().begin(), runtime_plan.domains().end(),
            [](const auto &domain) {
                return domain.routed_compute_policy == RoutedExpertComputePolicy::GateUpOwnedDownColumns ||
                       cpuJointDomain(domain) || gpuTensorDomain(domain);
            }))
            throw std::invalid_argument("Partitioned expert preparation requires the source-authenticated overload");
        return compile(runtime_plan, routed_expert_bytes_per_expert, {});
    }

    MoEExpertOverlayPreparationPlan MoEExpertOverlayPreparationPlan::build(
        const MoEExpertOverlayRuntimePlan &runtime_plan,
        const IModelLoader &loader,
        size_t routed_expert_bytes_per_expert)
    {
        const bool projection_mode = std::any_of(runtime_plan.domains().begin(), runtime_plan.domains().end(),
            [](const auto &domain) {
                return domain.routed_compute_policy == RoutedExpertComputePolicy::GateUpOwnedDownColumns;
            });
        const bool joint_mode=std::any_of(runtime_plan.domains().begin(),runtime_plan.domains().end(),
            [](const auto& domain){return cpuJointDomain(domain);});
        const bool gpu_tensor_mode = std::any_of(runtime_plan.domains().begin(), runtime_plan.domains().end(),
            [](const auto &domain) { return gpuTensorDomain(domain); });
        if (gpu_tensor_mode || joint_mode)
        {
            if (projection_mode)
                throw std::invalid_argument("Joint tensor sources cannot combine a separate gate/up-owned partition policy");
            return buildJointFragments(runtime_plan, loader, routed_expert_bytes_per_expert);
        }
        return projection_mode ? buildProjectionPartitioned(runtime_plan, loader)
                               : build(runtime_plan, routed_expert_bytes_per_expert);
    }

    MoEExpertOverlayPreparationPlan MoEExpertOverlayPreparationPlan::buildProjectionPartitioned(
        const MoEExpertOverlayRuntimePlan &runtime_plan,
        const IModelLoader &loader)
    {
        const auto &source = runtime_plan.sourcePlan();
        if (!source.usesExpertOverlayAuthority() || source.routed_tiers.size() != 1 ||
            source.placements.empty())
            throw std::invalid_argument("Projection preparation requires one complete routed domain");
        const auto &domain = runtime_plan.domainForTier(0);
        if (domain.participants.empty() ||
            domain.routed_compute_policy != RoutedExpertComputePolicy::GateUpOwnedDownColumns ||
            domain.routed_phase_policy != RoutedExpertPhasePolicy::Uniform)
            throw std::invalid_argument("Projection preparation requires resolved gate-up-owned-down-columns ownership and uniform phases");
        const auto type = domain.participants.front().address.device_type;
        for (const auto &participant : domain.participants)
        {
            if (!participant.address.isGPU() || participant.address.device_type != type)
                throw std::invalid_argument("Projection preparation requires a homogeneous GPU domain");
        }
        std::map<int, MoEExpertProjectionOwnership::Geometry> geometries;
        for (const auto &placement : source.placements)
        {
            // Sidecar and main layers need not share the same intermediate
            // width. Authenticate all three source matrices before publishing
            // any requests, rather than extrapolating one layer's geometry.
            const auto prefix = "blk." + std::to_string(placement.layer) + ".";
            const auto source_shape = [&](const char *suffix)
            {
                const auto name = prefix + suffix;
                const auto shape = loader.getTensorShape(name);
                if (!shape || shape->size() != 3 ||
                    std::any_of(shape->begin(), shape->end(), [](size_t extent)
                        { return extent == 0 || extent > static_cast<size_t>(std::numeric_limits<int>::max()); }))
                    throw std::invalid_argument("Projection preparation requires bounded GGUF [K,N,E] geometry: " + name);
                return *shape;
            };
            const auto gate = source_shape("ffn_gate_exps.weight");
            const auto up = source_shape("ffn_up_exps.weight");
            const auto down = source_shape("ffn_down_exps.weight");
            if (up != gate || down[0] != gate[1] || down[1] != gate[0] || down[2] != gate[2])
                throw std::invalid_argument("Projection preparation requires compatible gate/up/down geometry: " + prefix);
            const MoEExpertProjectionOwnership::Geometry geometry{
                static_cast<int>(gate[2]), static_cast<int>(gate[0]), static_cast<int>(gate[1])};
            if (placement.routed_expert_tier.size() != static_cast<size_t>(geometry.experts) ||
                std::any_of(placement.routed_expert_tier.begin(), placement.routed_expert_tier.end(),
                    [](int tier) { return tier != 0; }))
                throw std::invalid_argument("Projection preparation must cover the complete expert inventory");
            for (const auto &participant : domain.participants)
            {
                // Global domain coordinates survive rank/device filtering.
                (void)MoEExpertProjectionOwnership::gateUpOwnedDownColumns(
                    geometry, participant.participant_index, static_cast<int>(domain.participants.size()));
            }
            if (!geometries.emplace(placement.layer, geometry).second)
                throw std::invalid_argument("Projection preparation repeats one layer's ownership");
        }
        return compile(runtime_plan, 0, geometries);
    }

    MoEExpertOverlayPreparationPlan MoEExpertOverlayPreparationPlan::buildJointFragments(
        const MoEExpertOverlayRuntimePlan &runtime_plan, const IModelLoader &loader,
        size_t estimated_bytes)
    {
        const auto &source = runtime_plan.sourcePlan();
        const auto *native_source = dynamic_cast<const ModelLoader *>(&loader);
        if (!native_source || !source.usesExpertOverlayAuthority() || source.placements.empty())
            throw std::invalid_argument("Joint preparation requires original source-authenticated tier placements");
        for (const auto &domain : runtime_plan.domains())
            if (gpuTensorDomain(domain))
            {
                if (domain.scope != ExecutionDomainScope::RANK_LOCAL || domain.participants.empty() ||
                    domain.participants.size() > static_cast<size_t>(std::numeric_limits<int>::max()) ||
                    domain.routed_phase_policy != RoutedExpertPhasePolicy::Uniform)
                    throw std::invalid_argument("GPU tensor preparation requires original rank-local membership and uniform phases");
                const auto type = domain.participants.front().address.device_type;
                for (const auto &participant : domain.participants)
                    if (!participant.address.isGPU() || participant.address.device_type != type ||
                        !participant.world_rank_known || participant.world_rank != domain.owner_rank)
                        throw std::invalid_argument("GPU tensor preparation requires a homogeneous original MPI-rank domain");
            }
        std::vector<MoEOverlayLayerWeightManifest> manifests;
        for (const auto &placement : source.placements)
        {
            if (placement.routed_expert_tier.empty() ||
                placement.routed_expert_tier.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
                throw std::invalid_argument("Joint preparation requires a bounded original logical expert axis");
            auto manifest = buildMoEOverlayLayerWeightManifestFromLoader(*native_source, 1,
                static_cast<int>(placement.routed_expert_tier.size()), placement.layer).front();
            manifests.push_back(std::move(manifest));
        }
        const auto original = std::make_shared<const MoEExpertOwnerMap>(
            MoEExpertOwnerMap::buildShardPlacement(source, manifests));
        return compile(runtime_plan, estimated_bytes, {}, original);
    }

    MoEExpertOverlayPreparationPlan MoEExpertOverlayPreparationPlan::compile(
        const MoEExpertOverlayRuntimePlan &runtime_plan,
        size_t routed_expert_bytes_per_expert,
        const std::map<int, MoEExpertProjectionOwnership::Geometry> &projection_geometries,
        std::shared_ptr<const MoEExpertOwnerMap> joint_sources)
    {
        const auto &source = runtime_plan.sourcePlan();
        if (!source.usesExpertOverlayAuthority())
            return {};

        MoEExpertOverlayPreparationPlan result;
        result.original_source_plan_=runtime_plan.sourcePlanPtr();
        result.joint_owners_=joint_sources;
        constexpr ExpertGemmRegistry::WeightRole kRoles[] = {
            ExpertGemmRegistry::WeightRole::GATE,
            ExpertGemmRegistry::WeightRole::UP,
            ExpertGemmRegistry::WeightRole::DOWN,
        };

        for (size_t tier_index = 0; tier_index < source.routed_tiers.size(); ++tier_index)
        {
            const auto &tier = source.routed_tiers[tier_index];
            const auto &domain = runtime_plan.domainForTier(tier_index);
            for (const auto &participant : preparationParticipantsFor(domain))
            {
                const auto category = routedResidencyCategoryFor(tier, participant.device);
                auto &stats = statsFor(
                    result.diagnostics_,
                    tier.domain,
                    participant.device,
                    participant.participant_index,
                    participant.world_rank,
                    participant.world_rank_known,
                    participant.owner_rank,
                    category,
                    source.residency_policy);
                stats.fallback = stats.fallback || tier.fallback;
                stats.memory_budget_bytes = std::max(stats.memory_budget_bytes, tier.memory_budget_bytes);
            }
        }

        std::set<std::tuple<std::string, DeviceId, int, int, WeightResidencyCategory, int, int>> counted_experts;
        std::optional<MoEExpertOwnerMap> owner_map;
        if(joint_sources)owner_map=*joint_sources;
        else if (std::any_of(runtime_plan.domains().begin(), runtime_plan.domains().end(),
                        [](const auto &domain)
                        {
                            return (domain.routed_compute_policy == RoutedExpertComputePolicy::Apportioned ||
                                    domain.routed_compute_policy == RoutedExpertComputePolicy::GateUpOwnedDownColumns) &&
                                   domain.participants.size() > 1;
                        }))
        {
            owner_map = MoEExpertOwnerMap::build(
                source,
                MoEExpertOwnerMapBuildOptions{.reject_tensor_sharded_domains = false});
        }

        std::map<std::pair<int,int>,std::shared_ptr<const ExpertShardSourceSelection>> joint_selections;
        for (const auto &placement : source.placements)
        {
            const auto projection_geometry = projection_geometries.empty()
                ? std::nullopt : std::optional(projection_geometries.at(placement.layer));
            for (size_t expert_index = 0; expert_index < placement.routed_expert_tier.size(); ++expert_index)
            {
                const int tier_index = placement.routed_expert_tier[expert_index];
                if (tier_index < 0 || tier_index >= static_cast<int>(source.routed_tiers.size()))
                {
                    std::ostringstream message;
                    message << "MoE expert overlay preparation plan has invalid tier "
                            << tier_index << " for layer " << placement.layer
                            << " expert " << expert_index;
                    throw std::runtime_error(message.str());
                }

                const auto &tier = source.routed_tiers[static_cast<size_t>(tier_index)];
                const auto &domain = runtime_plan.domainForTier(static_cast<size_t>(tier_index));
                const auto owner_participants = preparationParticipantsForExpert(
                         domain,
                         owner_map ? &*owner_map : nullptr,
                         runtime_plan.currentWorldRank(),
                         placement.layer,
                         static_cast<int>(expert_index));
                const auto all_participants = projection_geometry
                    ? preparationParticipantsFor(domain) : std::vector<PreparationParticipant>{};
                for (const auto role : kRoles)
                {
                    // Only gate/up follows an expert owner under the explicit
                    // projection contract. All locally addressable participants
                    // retain their down slice, even when that owner is remote.
                    const auto &participants = projection_geometry && role == ExpertGemmRegistry::WeightRole::DOWN
                        ? all_participants : owner_participants;
                    for (const auto &participant : participants)
                    {
                        const auto category = routedResidencyCategoryFor(tier, participant.device);
                        auto &stats = statsFor(
                            result.diagnostics_,
                            tier.domain,
                            participant.device,
                            participant.participant_index,
                            participant.world_rank,
                            participant.world_rank_known,
                            participant.owner_rank,
                            category,
                            source.residency_policy);
                        const auto expert_key = std::make_tuple(
                            tier.domain,
                            participant.device,
                            participant.participant_index,
                            participant.world_rank,
                            category,
                            placement.layer,
                            static_cast<int>(expert_index));
                        if (role == ExpertGemmRegistry::WeightRole::GATE && counted_experts.insert(expert_key).second)
                        {
                            ++stats.assigned_routed_experts;
                            stats.estimated_routed_bytes += routed_expert_bytes_per_expert;
                        }
                        ++stats.planned_engine_count;
                        stats.fallback = stats.fallback || tier.fallback;
                        stats.memory_budget_bytes = std::max(stats.memory_budget_bytes, tier.memory_budget_bytes);

                        MoEExpertOverlayPreparationRequest request;
                        request.layer = placement.layer;
                        request.expert_id = static_cast<int>(expert_index);
                        request.role = role;
                        request.tier_index = tier_index;
                        request.tier_name = tier.name;
                        request.domain_name = tier.domain;
                        request.device = participant.device;
                        request.participant_index = participant.participant_index;
                        request.participant_world_rank = participant.world_rank;
                        request.participant_world_rank_known = participant.world_rank_known;
                        request.owner_world_rank = participant.owner_rank;
                        request.residency_category = category;
                        request.residency_policy = source.residency_policy;
                        request.estimated_routed_bytes = routed_expert_bytes_per_expert;
                        request.memory_budget_bytes = tier.memory_budget_bytes;
                        request.fallback = tier.fallback;
                        if(cpuJointDomain(domain) || gpuTensorDomain(domain)) {
                            if(!joint_sources)throw std::invalid_argument("Joint preparation lacks original source map");
                            const auto& descriptors=joint_sources->participants();
                            const auto member=std::find_if(descriptors.begin(),descriptors.end(),[&](const auto& p){
                                return p.domain_name==domain.name && p.domain_participant_index==participant.participant_index &&
                                    p.world_rank==participant.world_rank && p.device==participant.device;
                            });
                            if(member==descriptors.end())throw std::invalid_argument("Joint preparation lost its original member");
                            auto& selection=joint_selections[{placement.layer,member->participant_id}];
                            if(!selection)selection=ExpertShardSourceSelection::fromOriginalPlacement(
                                *joint_sources,placement.layer,member->participant_id);
                            request.joint_source=selection;
                            request.projection_ownership=request.joint_source->ownership();
                        }
                        else if (projection_geometry)
                            request.projection_ownership = MoEExpertProjectionOwnership::gateUpOwnedDownColumns(
                                *projection_geometry, participant.participant_index,
                                static_cast<int>(domain.participants.size()));
                        result.requests_.push_back(std::move(request));
                    }
                }
            }
        }

        sortDiagnostics(result.diagnostics_);
        result.rebuildQueryIndex();
        return result;
    }

    WeightPlan MoEExpertOverlayPreparationPlan::sourceWeightPlan(
        const IModelLoader &loader, ModelContextId model_id) const
    {
        using Role = ExpertGemmRegistry::WeightRole;
        constexpr std::array<WeightRole, 3> roles{
            WeightRole::MoEExpertGate, WeightRole::MoEExpertUp, WeightRole::MoEExpertDown};
        constexpr std::array<const char *, 3> suffixes{
            "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        // Group by semantic role and exact endpoint, never by the physical
        // ordinal alone. An ordinal can legitimately recur on another rank.
        using Key = std::tuple<int, Role, std::string, DeviceId, int, int>;
        std::map<Key, std::vector<const MoEExpertOverlayPreparationRequest *>> groups;
        std::set<DeviceId> devices;
        for (const auto &request : requests_)
        {
            groups[{request.layer, request.role, request.domain_name, request.device,
                request.participant_world_rank_known ? request.participant_world_rank : -1,
                request.participant_index}].push_back(&request);
            devices.insert(request.device);
        }
        InferenceStrategy strategy;
        strategy.mode = WeightInferenceMode::ExpertOverlayRank;
        strategy.model_id = model_id;
        strategy.devices.assign(devices.begin(), devices.end());
        WeightPlan plan(std::move(strategy), PhysicalMemoryOwner::RoutedExpertWeights);
        for (const auto &[key, requests] : groups)
        {
            const auto &first = *requests.front();
            const auto role_index = static_cast<size_t>(first.role);
            const auto role = roles.at(role_index);
            const auto name = "blk." + std::to_string(first.layer) + "." + suffixes.at(role_index);
            const auto shape = loader.getTensorShape(name);
            if (!shape || shape->size() != 3 ||
                std::any_of(shape->begin(), shape->end(), [](size_t extent) { return extent == 0; }))
                throw std::invalid_argument("Overlay source plan requires a nonempty GGUF [K,N,E] parent: " + name);
            if (first.projection_ownership)
            {
                const auto projection = first.projection_ownership->projection(role);
                if ((*shape)[0] != static_cast<size_t>(projection.source_columns) ||
                    (*shape)[1] != static_cast<size_t>(projection.source_rows) ||
                    (*shape)[2] != static_cast<size_t>(first.projection_ownership->geometry().experts))
                    throw std::invalid_argument("Overlay source geometry differs from its projection contract: " + name);
            }
            std::vector<int> experts;
            for (const auto *request : requests)
            {
                if (request->expert_id < 0 || static_cast<size_t>(request->expert_id) >= (*shape)[2])
                    throw std::invalid_argument("Overlay source expert lies outside GGUF geometry: " + name);
                if (request->projection_ownership != first.projection_ownership ||
                    request->residency_category != first.residency_category)
                    throw std::logic_error("Overlay source requests disagree on preparation identity: " + name);
                experts.push_back(request->expert_id);
            }
            std::sort(experts.begin(), experts.end());
            if (std::adjacent_find(experts.begin(), experts.end()) != experts.end())
                throw std::logic_error("Overlay source plan repeats one expert projection: " + name);

            WeightRequirement requirement;
            requirement.canonical_name = name;
            requirement.role = role;
            requirement.derivation = WeightDerivationKind::ExpertSlice;
            requirement.layer = first.layer;
            requirement.target_device = first.device;
            requirement.lookup_device = DeviceId::cpu();
            requirement.bypass_tensor_parallel = true;
            requirement.residency_category = first.residency_category;
            requirement.overlay_domain = first.domain_name;
            requirement.overlay_participant_index = first.participant_index;
            requirement.overlay_participant_world_rank = std::get<4>(key);
            requirement.host_policy = first.device.is_gpu()
                ? WeightHostPolicy::RequiredUntilPreparedOrTransferred : WeightHostPolicy::RequiredForCPUExecution;
            requirement.expected_prepared_kind = PreparedWeightKind::MoeExpertSlab;
            // These extents describe the bytes the source loader actually
            // returns, not the smaller prepared down slice on the accelerator.
            requirement.slice.source_rows = (*shape)[0];
            requirement.slice.source_cols = (*shape)[1];
            requirement.slice.row_count = (*shape)[0];
            requirement.slice.col_count = (*shape)[1];
            requirement.slice.expert_start = static_cast<size_t>(experts.front());
            requirement.slice.expert_count = experts.size();
            requirement.slice.expert_ids = std::move(experts);
            requirement.slice.inner_is_presliced = true;
            if(first.joint_source) {
                for(const auto* request:requests)
                    if(!request->joint_source || *request->joint_source!=*first.joint_source)
                        throw std::invalid_argument("CPU joint grouped source changed its original selection");
                if(requirement.slice.expert_ids!=std::vector<int>(first.joint_source->expertIds().begin(),
                    first.joint_source->expertIds().end()))
                    throw std::invalid_argument("Joint source cannot silently narrow its selected expert inventory");
                requirement.joint_source=first.joint_source;
                requirement.projection_ownership=first.projection_ownership;
                requirement.tp_rank_or_device_index=first.participant_index;
                requirement.slice=first.joint_source->sourceLoadSlice(role);
            }
            else if (first.projection_ownership && !first.projection_ownership->hasMovableProjectionSet())
            {
                // The original loader copies native N/K rectangles in bounded
                // windows. Do not load full parents or reinterpret their row
                // stride as the narrower down matrix's physical layout.
                requirement.projection_ownership = first.projection_ownership;
                requirement.tp_rank_or_device_index = first.participant_index;
                const auto projection = first.projection_ownership->projection(role);
                requirement.slice.row_start = static_cast<size_t>(projection.first_column);
                requirement.slice.row_count = static_cast<size_t>(projection.columns);
                requirement.slice.col_start = static_cast<size_t>(projection.first_row);
                requirement.slice.col_count = static_cast<size_t>(projection.rows);
                requirement.slice.inner_is_presliced = false;
            }
            plan.add(std::move(requirement));
        }
        // Empty initial residency is valid. The retained endpoint may receive
        // an economical move later; it has no source payload to load today.
        return plan;
    }

    std::shared_ptr<const ExpertShardSourceSelection> MoEExpertOverlayPreparationPlan::shardSourceFor(
        int layer,const MoEExpertOwnerParticipant& participant) const
    {
        std::shared_ptr<const ExpertShardSourceSelection> selected;
        if (query_index_)
        {
            const auto it = query_index_->shard_sources.find(QueryIndex::ParticipantLayerKey{
                layer, participant.domain_name, participant.domain_participant_index,
                participant.world_rank, participant.device});
            if (it != query_index_->shard_sources.end())
            {
                if (it->second.invalid || !it->second.selected ||
                    it->second.selected->participant() != participant)
                    throw std::invalid_argument("Joint preparation changed its original source selection");
                selected = it->second.selected;
            }
        }
        if(!selected) {
            // No projection request is necessary for an initially empty tier.
            // Derive only metadata from the SAME original canonical source;
            // a filtered-away nonempty selection cannot gain scope this way.
            const auto* original=joint_owners_?joint_owners_->participantForId(participant.participant_id):nullptr;
            if(!original || *original!=participant ||
               !joint_owners_->expertsForParticipant(layer,participant.participant_id).empty())
                throw std::invalid_argument("Joint preparation has no exact original member source");
            selected=ExpertShardSourceSelection::fromOriginalPlacement(*joint_owners_,layer,participant.participant_id);
            if(!selected->expertIds().empty())
                throw std::logic_error("Empty preparation metadata acquired selected expert payload");
        }
        return selected;
    }

    bool MoEExpertOverlayPreparationPlan::hasRequestsForDevice(DeviceId device) const
    {
        return query_index_ && query_index_->present_devices.contains(device);
    }

    bool MoEExpertOverlayPreparationPlan::hasAcceleratorRequests() const
    {
        return query_index_ && query_index_->has_accelerator;
    }

    bool MoEExpertOverlayPreparationPlan::hasCpuRoutedAssignments() const
    {
        return query_index_ && query_index_->has_cpu;
    }

    std::vector<DeviceId> MoEExpertOverlayPreparationPlan::acceleratorDevices() const
    {
        return query_index_ ? query_index_->accelerator_devices : std::vector<DeviceId>{};
    }

    MoEExpertOverlayPreparationPlan MoEExpertOverlayPreparationPlan::filteredForRank(
        const OverlayRankPlan &rank_plan) const
    {
        MoEExpertOverlayPreparationPlan filtered;
        filtered.original_source_plan_=original_source_plan_;
        filtered.joint_owners_=joint_owners_;
        filtered.requests_.reserve(requests_.size());
        std::set<std::tuple<std::string, DeviceId, int, int, WeightResidencyCategory, int, int>> counted_experts;

        for (const auto &request : requests_)
        {
            if (!requestBelongsToRank(request, rank_plan))
                continue;

            auto filtered_request = request;
            filtered_request.residency_category = categoryForFilteredRank(request, rank_plan);
            filtered.requests_.push_back(filtered_request);

            auto &stats = recordRequestStats(filtered.diagnostics_, filtered_request);
            const auto expert_key = std::make_tuple(
                filtered_request.domain_name,
                filtered_request.device,
                filtered_request.participant_index,
                filtered_request.participant_world_rank,
                filtered_request.residency_category,
                filtered_request.layer,
                filtered_request.expert_id);
            if (filtered_request.role == ExpertGemmRegistry::WeightRole::GATE && counted_experts.insert(expert_key).second)
            {
                ++stats.assigned_routed_experts;
                stats.estimated_routed_bytes += filtered_request.estimated_routed_bytes;
            }
        }

        sortDiagnostics(filtered.diagnostics_);
        filtered.rebuildQueryIndex();
        return filtered;
    }

    MoEExpertOverlayPreparationPlan MoEExpertOverlayPreparationPlan::filteredForDevice(
        DeviceId device) const
    {
        return filteredForDevices({device});
    }

    MoEExpertOverlayPreparationPlan MoEExpertOverlayPreparationPlan::filteredForDevices(
        const std::vector<DeviceId> &devices) const
    {
        if (devices.empty() ||
            std::any_of(
                devices.begin(),
                devices.end(),
                [](DeviceId device)
                { return !device.is_valid(); }))
        {
            throw std::invalid_argument(
                "ExpertOverlay preparation device set must be non-empty and valid");
        }
        std::set<DeviceId> device_set(devices.begin(), devices.end());
        if (device_set.size() != devices.size())
        {
            throw std::invalid_argument(
                "ExpertOverlay preparation device set contains duplicates");
        }

        MoEExpertOverlayPreparationPlan filtered;
        filtered.original_source_plan_=original_source_plan_;
        filtered.joint_owners_=joint_owners_;
        filtered.requests_.reserve(requests_.size());
        std::set<std::tuple<std::string, DeviceId, int, int, WeightResidencyCategory, int, int>> counted_experts;

        for (const auto &request : requests_)
        {
            if (!device_set.contains(request.device))
                continue;

            filtered.requests_.push_back(request);
            auto &stats = recordRequestStats(filtered.diagnostics_, request);
            const auto expert_key = std::make_tuple(
                request.domain_name,
                request.device,
                request.participant_index,
                request.participant_world_rank,
                request.residency_category,
                request.layer,
                request.expert_id);
            if (request.role == ExpertGemmRegistry::WeightRole::GATE && counted_experts.insert(expert_key).second)
            {
                ++stats.assigned_routed_experts;
                stats.estimated_routed_bytes += request.estimated_routed_bytes;
            }
        }

        sortDiagnostics(filtered.diagnostics_);
        filtered.rebuildQueryIndex();
        return filtered;
    }

    MoEExpertOverlayPreparationPlan MoEExpertOverlayPreparationPlan::filteredForGraphScope(
        const MoEExpertOverlayRuntimePlan &runtime, const MoEExpertOverlayGraphScope &scope) const
    {
        scope.validate(runtime, scope.device());
        MoEExpertOverlayPreparationPlan filtered;
        filtered.original_source_plan_=original_source_plan_;
        filtered.joint_owners_=joint_owners_;
        filtered.requests_.reserve(requests_.size());
        std::set<std::tuple<std::string, DeviceId, int, int, WeightResidencyCategory, int, int>> counted_experts;

        for (const auto &request : requests_)
        {
            if (!request.participant_world_rank_known ||
                !scope.contains(request.domain_name, request.device,
                    request.participant_world_rank, request.participant_index))
                continue;

            filtered.requests_.push_back(request);
            auto &stats = recordRequestStats(filtered.diagnostics_, request);
            const auto expert_key = std::make_tuple(
                request.domain_name,
                request.device,
                request.participant_index,
                request.participant_world_rank,
                request.residency_category,
                request.layer,
                request.expert_id);
            if (request.role == ExpertGemmRegistry::WeightRole::GATE && counted_experts.insert(expert_key).second)
            {
                ++stats.assigned_routed_experts;
                stats.estimated_routed_bytes += request.estimated_routed_bytes;
            }
        }

        sortDiagnostics(filtered.diagnostics_);
        filtered.rebuildQueryIndex();
        return filtered;
    }

    bool MoEExpertOverlayPreparationPlan::shouldPrepare(
        DeviceId device,
        int layer,
        int expert_id,
        ExpertGemmRegistry::WeightRole role) const
    {
        return requestFor(device, layer, expert_id, role) != nullptr;
    }

    const MoEExpertOverlayPreparationRequest *MoEExpertOverlayPreparationPlan::requestFor(
        DeviceId device,
        int layer,
        int expert_id,
        ExpertGemmRegistry::WeightRole role) const
    {
        if (!query_index_) return nullptr;
        const auto it = query_index_->request_by_dler.find(
            QueryIndex::DeviceLayerExpertRoleKey{device, layer, expert_id, static_cast<int>(role)});
        return it == query_index_->request_by_dler.end() ? nullptr : &requests_[it->second];
    }

    const MoEExpertOverlayPreparationRequest *MoEExpertOverlayPreparationPlan::requestForParticipant(
        const std::string &domain_name,
        DeviceId device,
        int participant_world_rank,
        int participant_index,
        int layer,
        int expert_id,
        ExpertGemmRegistry::WeightRole role) const
    {
        if (!query_index_) return nullptr;
        const auto it = query_index_->request_by_participant.find(
            QueryIndex::ParticipantRequestKey{
                domain_name, device, participant_world_rank, participant_index,
                layer, expert_id, static_cast<int>(role)});
        return it == query_index_->request_by_participant.end() ? nullptr : &requests_[it->second];
    }

    bool MoEExpertOverlayPreparationPlan::hasAnyRequestForDeviceLayerRole(
        DeviceId device,
        int layer,
        ExpertGemmRegistry::WeightRole role) const
    {
        if (!query_index_) return false;
        return query_index_->lists_by_dlr.contains(
            QueryIndex::DeviceLayerRoleKey{device, layer, static_cast<int>(role)});
    }

    std::vector<std::string> MoEExpertOverlayPreparationPlan::domainsForDeviceLayerRole(
        DeviceId device,
        int layer,
        ExpertGemmRegistry::WeightRole role) const
    {
        if (!query_index_) return {};
        const auto it = query_index_->lists_by_dlr.find(
            QueryIndex::DeviceLayerRoleKey{device, layer, static_cast<int>(role)});
        return it == query_index_->lists_by_dlr.end() ? std::vector<std::string>{} : it->second.domains;
    }

    std::vector<int> MoEExpertOverlayPreparationPlan::expertsForDeviceLayerRole(
        DeviceId device,
        int layer,
        ExpertGemmRegistry::WeightRole role) const
    {
        if (!query_index_) return {};
        const auto it = query_index_->lists_by_dlr.find(
            QueryIndex::DeviceLayerRoleKey{device, layer, static_cast<int>(role)});
        return it == query_index_->lists_by_dlr.end() ? std::vector<int>{} : it->second.experts;
    }

    std::vector<int> MoEExpertOverlayPreparationPlan::expertsForDomainDeviceLayerRole(
        const std::string &domain_name,
        DeviceId device,
        int layer,
        ExpertGemmRegistry::WeightRole role) const
    {
        if (!query_index_) return {};
        const auto it = query_index_->experts_by_ddlr.find(
            QueryIndex::DomainDeviceLayerRoleKey{domain_name, device, layer, static_cast<int>(role)});
        return it == query_index_->experts_by_ddlr.end() ? std::vector<int>{} : it->second;
    }

} // namespace llaminar2
