/**
 * @file DeepSeekV41TensorParallel.cpp
 * @brief Shares of several cards and admission of their domain.
 */
#include "DeepSeekV41TensorParallel.h"

#include "DeepSeekV41Config.h"
#include "../ModelCapabilities.h"
#include "../deepseek4/DeepSeekV4Config.h"
#include "collective/PeerPushBank.h"
#include "config/TensorParallelConfig.h"
#include "execution/moe/MoERoutedExpertPlacementPlan.h"
#include "loaders/ModelLoader.h"
#include "planning/ModelMemoryProfile.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace llaminar2
{
namespace
{
void require(bool condition, const std::string &message)
{
    if (!condition) throw std::invalid_argument("DeepSeek V4.1: " + message);
}
} // namespace

DeepSeekV4MemoryGeometry groupedAttentionDimensions(const DeepSeekV41MemoryGeometry &model)
{
    DeepSeekV4MemoryGeometry g{};
    g.hidden = model.hidden;
    g.heads = model.heads;
    g.head_dim = model.head_dim;
    g.q_rank = model.q_rank;
    g.o_groups = model.output_groups;
    g.o_rank = model.output_rank;
    return g;
}

std::optional<DeepSeekV4MemoryGeometry> groupedAttentionDimensions(const ModelMemoryProfile &profile)
{
    if (profile.deepseek_v4) return *profile.deepseek_v4;
    if (profile.deepseek_v41) return groupedAttentionDimensions(*profile.deepseek_v41);
    return std::nullopt;
}

std::optional<DeepSeekV4MemoryGeometry> groupedAttentionDimensions(const GGUFModel &model)
{
    if (model.architecture == kDeepSeekV4Architecture) return DeepSeekV4MemoryGeometry::fromConfig(DeepSeekV4Config(model));
    if (model.architecture == kDeepSeekV41Architecture) return groupedAttentionDimensions(DeepSeekV41MemoryGeometry::fromConfig(DeepSeekV41Config(model)));
    return std::nullopt;
}

DeepSeekV41DenseShare deepSeekV41DenseShare(const DeepSeekV41MemoryGeometry &model, const DeviceShardingAssignment &assignment, int participants)
{
    if (participants == 1) return DeepSeekV41DenseShare::whole(model);
    const auto part = DeepSeekV4TensorParallelGeometry::partition(groupedAttentionDimensions(model), participants).shardForAssignment(assignment);
    require(assignment.native_shared_ffn_width == static_cast<int>(model.expert_width) && assignment.d_ff_count > 0, "a card has no part of the shared expert");
    return {.heads = static_cast<std::uint32_t>(part.head_count), .output_groups = static_cast<std::uint32_t>(part.group_count),
            .shared_width = static_cast<std::uint32_t>(assignment.d_ff_count), .participants = static_cast<std::uint32_t>(participants)};
}

const RoutedExpertDomain &deepSeekV41DenseCards(const MoERoutedExpertPlacementPlan &plan)
{
    const auto found = std::ranges::find(plan.domains, plan.continuation_domain, &RoutedExpertDomain::name);
    require(plan.usesExpertOverlayAuthority() && found != plan.domains.end() && !plan.routed_tiers.empty(), "several cards need one expert tier that names them");
    const auto &cards = *found;
    require(plan.effectiveBaseModelDomain() == cards.name && plan.shared_expert_domain == cards.name && plan.routed_tiers.front().domain == cards.name,
            "the cards that compute the dense layers also hold the shared expert and the first tier of routed experts");
    require(plan.continuation_domain_spec.effectiveDensePolicy() == DenseParallelPolicy::TensorParallel,
            "several cards compute the dense layers together; --moe-continuation-dense-policy must be tensor-parallel");
    require(cards.participants.size() == static_cast<std::size_t>(PeerPushBank::participants),
            "one or " + std::to_string(PeerPushBank::participants) + " cards can compute the dense layers, not " + std::to_string(cards.participants.size()) +
                "; the sums inside the grids have one receive bank per card");
    require(cards.scope == ExecutionDomainScope::RANK_LOCAL && cards.owner_rank >= 0 && (cards.backend == CollectiveBackendType::NCCL || cards.backend == CollectiveBackendType::AUTO),
            "the cards of the dense layers belong to one rank and use NCCL");
    require(cards.weights.empty() || std::ranges::all_of(cards.weights, [&](float weight) { return weight == cards.weights.front() && weight > 0; }),
            "the cards take equal parts of the dense layers; remove their weights");
    for (const auto &domain : plan.domains)
        require(domain.routed_compute_policy == RoutedExpertComputePolicy::Apportioned, "every routed expert stays whole; remove tensor-sharded expert computation");
    for (auto card = cards.participants.begin(); card != cards.participants.end(); ++card)
        require(card->toLocalDeviceId().is_cuda() && card->sameHost(cards.participants.front()) && card->numa_node == cards.participants.front().numa_node &&
                    std::none_of(cards.participants.begin(), card, [&](const auto &other) { return other.toLocalDeviceId() == card->toLocalDeviceId(); }),
                "the cards of the dense layers must be distinct CUDA devices on the NUMA node of their rank");
    return cards;
}
} // namespace llaminar2
