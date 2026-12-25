/** @file CohortRouteBroadcast.h
 * @brief Participant-local endpoint of a rooted routed-output publication.
 *
 * A root borrows the return collective's in-place slot sums, the original
 * router factors and the final dynamic assignment ledger. A receiver must not
 * have access to those operands. The communicator is either the admitted
 * peer-push endpoint or the existing node-local mapped publication channel.
 * Neither representation allocates an additional dense row bank.
 */
#pragma once

#include "collective/PeerPushReduction.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchangeABI.h"

namespace llaminar2
{
    /** @brief Kernel argument sealed against the original TP membership and row geometry. */
    struct CohortRouteBroadcast
    {
        const float *slots = nullptr;
        const float *weights = nullptr;
        MoEDomainRouteAssignmentLedger owners{};
        unsigned topK = 0;
        int root = -1;
        PeerPushBinding direct{};
        MoENodeLocalDensePublicationDeviceBinding mapped{};
        /** Optional replay witness: completed FP32 payload bytes sent and
         * received by this endpoint, excluding protocol metadata. */
        unsigned long long *traffic = nullptr;

        /** @return True even for a partial endpoint. Never let a malformed
         * device-side topK select a collective that skipped host validation. */
        [[nodiscard]] bool present() const noexcept
        {
            return root != -1 || topK || slots || weights || traffic || owners.participant_ids || owners.capacity ||
                direct.endpoints || direct.abort || direct.rank != -1 || mapped.control || mapped.payload ||
                mapped.peers || mapped.local_peer;
        }

        /** @brief Reject ambiguous endpoints, invalid strides and detached ledgers before capture. */
        [[nodiscard]] bool valid(int rows, int width) const noexcept
        {
            if (rows <= 0 || width <= 0 || !topK || root < 0 ||
                std::uint64_t(rows) * width > UINT32_MAX || std::uint64_t(rows) * topK > UINT32_MAX)
                return false;
            const bool push = direct.endpoints != nullptr;
            if (push)
            {
                const auto &layout = direct.layout;
                if (mapped.control || mapped.payload || mapped.peers || mapped.local_peer ||
                    !direct.abort || !layout.blocks || layout.participants < 2 ||
                    layout.blocks > UINT32_MAX || layout.bank_elements != layout.blocks * PeerPushLayout::elements_per_block ||
                    root >= layout.participants || direct.rank < 0 || direct.rank >= layout.participants) return false;
            }
            else if (direct.abort || direct.rank != -1 || !mapped.valid() || mapped.root_participant != root ||
                mapped.isRoot() != (root == mapped.participant_id) || mapped.element_capacity < std::uint64_t(rows) * width)
                return false;
            if (root == (push ? direct.rank : mapped.participant_id))
                return slots && weights && slots != weights && owners.validFor(static_cast<unsigned>(rows) * topK);
            return !slots && !weights && !owners.participant_ids && !owners.capacity;
        }
    };
}
