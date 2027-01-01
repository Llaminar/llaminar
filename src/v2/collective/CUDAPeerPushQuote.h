/**
 * @file CUDAPeerPushQuote.h
 * @brief Pure CUDA communicator quotation shared by discovery and live NCCL setup.
 *
 * The directed clique and the minimum simultaneous residency are properties of
 * the selected participants, not of the entire host. Only this contract turns
 * those observations into a storage requirement. PMA owns the eventual grant.
 */
#pragma once
#include "collective/PeerPushReduction.h"
#include "collective/RankOrderedPeerPushOptIn.h"
#include <vector>

namespace llaminar2
{
    /** @return Bank elements admitted for CUDA peer push: 512K (64 inline channels for wide serving/DSpark) when residency supports it, else 320K (40) or 256K (32). */
    [[nodiscard]] constexpr std::size_t cudaPeerPushBankElements(std::size_t residency) noexcept
    {
        constexpr std::size_t kWideInlineElements = 2u * PeerPushLayout::inline_channels * PeerPushLayout::inline_channel_columns;
        constexpr std::size_t kMidInlineElements = 2u * 40u * PeerPushLayout::inline_channel_columns;
        if (residency >= PeerPushLayout::blocksFor(kWideInlineElements)) return kWideInlineElements;
        if (residency >= PeerPushLayout::blocksFor(kMidInlineElements)) return kMidInlineElements;
        return rankOrderedPushMaxElements;
    }

    /** @return Original endpoint obligations, empty when the policy selects ordinary NCCL.
     * @throws std::invalid_argument If the required transport is not admissible.
     * @param ordinals Physical CUDA endpoints in communicator order.
     * @param request Frozen policy from the original owner process.
     * @param coverage Directed access among just these endpoints.
     * @param residency Smallest observed block capacity of all members.
     */
    [[nodiscard]] inline std::vector<RankOrderedNativeResources> quoteCUDAPeerPush(
        std::span<const int> ordinals, RankOrderedPeerPushRequest request,
        PeerAccessCoverage coverage, std::size_t residency)
    {
        if (request == RankOrderedPeerPushRequest::Disabled) return {};
        if (ordinals.size() < 2 || coverage != PeerAccessCoverage::Complete)
        {
            if (request == RankOrderedPeerPushRequest::Required)
                throw std::invalid_argument("CUDA direct peer-push required (LLAMINAR_CUDA_PEER_PUSH=1) but complete directed P2P clique is unavailable");
            return {};
        }
        if (residency < PeerPushLayout::blocksFor(rankOrderedPushMaxElements))
        {
            if (request == RankOrderedPeerPushRequest::Required)
                throw std::invalid_argument("CUDA direct peer-push required but simultaneous SM block residency is insufficient");
            return {};
        }
        if (ordinals.size() > std::size_t(std::numeric_limits<int>::max()))
            throw std::overflow_error("CUDA peer-push participant count overflow");
        const auto layout = PeerPushLayout::create(cudaPeerPushBankElements(residency), static_cast<int>(ordinals.size()), residency);
        const auto bytes = layout.inboxBytes() + layout.flagBytes() + layout.channelTableBytes();
        std::vector<RankOrderedNativeResources> resources;
        resources.reserve(ordinals.size());
        for (const int ordinal : ordinals)
        {
            const auto device = DeviceId::cuda(ordinal);
            if (ordinal < 0 || rankOrderedResourcesForDevice(resources, device))
                throw std::invalid_argument("CUDA peer-push requires distinct physical endpoints");
            resources.push_back({device, bytes, 1u});
        }
        return resources;
    }
}
