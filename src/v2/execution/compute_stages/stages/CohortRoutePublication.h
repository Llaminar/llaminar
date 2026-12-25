/** @file CohortRoutePublication.h
 * @brief A rooted FP32 route publication whose sole consumer owns its CUDA grid.
 *
 * The graph declares this collective explicitly, after the sparse reduction.
 * It may be contracted only with the sole consumer, never launched separately:
 * the dense tensor is a logical edge, not a second materialization of the fold.
 */
#pragma once

#include "collective/CohortRouteBroadcast.h"
#include "collective/ILocalTPContext.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchange.h"
#include "execution/moe/MoERuntimeTable.h"
#include "tensors/Tensors.h"

namespace llaminar2
{
    /** @brief Resolve once at graph construction from the communicator's
     * admitted transport, not from individual endpoint capabilities. */
    enum class CohortRouteChannel { MappedBank, PeerPush };

    /** @brief The arena owns the root slots. The runtime table owns both live
     * planes across migration; the TP context or mapped exchange owns progress. */
    struct CohortRouteSource
    {
        ILocalTPContext *tp;
        int participant, root;
        CohortRouteChannel channel;
        std::shared_ptr<MoEOverlayNodeLocalRouteExchange> exchange;
        int rows, width, topK;
        TensorBase *slots;
        BufferId slotBuffer;
        MoEDomainRouteAssignmentLedger owners;
        MoERuntimeRouteWeightBinding weights;

        /** @brief Resolve only immutable endpoints. Never sample route values or epochs. */
        [[nodiscard]] CohortRouteBroadcast bind(DeviceId device) const
        {
            CohortRouteBroadcast b{};
            if (!device.is_cuda() || !tp || !tp->isLocal() || tp->backend() != CollectiveBackendType::NCCL ||
                participant < 0 || participant >= tp->degree() || root < 0 || root >= tp->degree() ||
                rows <= 0 || width <= 0 || topK <= 0 || (participant == root) != bool(slots))
                throw std::invalid_argument("Invalid inline route broadcast membership or shape");
            b.root = root;
            b.topK = topK;
            if (slots)
            {
                if (!weights.validFor(rows, topK))
                    throw std::invalid_argument("Inline route broadcast lost its original router factors");
                b.slots = static_cast<const float *>(slots->gpu_data_ptr());
                if (!b.slots)
                    throw std::logic_error("Inline route broadcast requires prepared root slot storage");
                if (std::uint64_t(rows) * topK > UINT32_MAX || !owners.validFor(std::uint32_t(rows) * topK))
                    throw std::invalid_argument("Inline route broadcast lacks a complete root assignment ledger");
                b.owners = owners;
                b.weights = weights.weights;
            }
            if (!exchange || !exchange->materialized() || exchange->rootParticipant() != root)
                throw std::logic_error("Unmaterialized or foreign route exchange");
            // The communicator may have no peer-push quote, e.g. when native
            // peer transport was explicitly disabled. Never silently change
            // channels if the original communicator no longer matches.
            if ((channel == CohortRouteChannel::PeerPush) != tp->hasRankOrderedPeerPush())
                throw std::invalid_argument("Inline route publication changed communicator policy");
            if (channel == CohortRouteChannel::MappedBank)
            {
                b.mapped = exchange->densePublicationBinding(device);
                if (b.mapped.participant_id != participant || b.mapped.peer_count != unsigned(tp->degree() - 1))
                    throw std::invalid_argument("Foreign mapped route publication");
            }
            else if (channel != CohortRouteChannel::PeerPush || !tp->exportPeerPushBinding(participant, b.direct) ||
                b.direct.rank != participant || b.direct.layout.participants != tp->degree())
                throw std::invalid_argument("Missing original peer-push route publication");
            if (!b.valid(rows, width)) throw std::invalid_argument("Incomplete inline route broadcast");
            return b;
        }

        /** @brief Bind the captured transport and every borrowed plane to its original address. */
        template<class Mix> void signature(Mix mix) const
        {
            const auto address = [&](const auto *p) { mix(reinterpret_cast<std::uintptr_t>(p)); };
            address(tp); address(exchange.get()); address(slots); address(owners.participant_ids); address(weights.weights);
            mix(participant); mix(root); mix(static_cast<unsigned>(channel)); mix(rows); mix(width); mix(topK); mix(static_cast<unsigned>(slotBuffer));
            mix(owners.capacity); mix(weights.capacity); mix(static_cast<unsigned>(weights.projection));
        }
    };

    /** @brief Non-executable original collective. A missed contraction is a construction error. */
    class CohortRoutePublication final : public IComputeStage
    {
    public:
        CohortRoutePublication(DeviceId device, CohortRouteSource input, TensorBase *output, BufferId buffer)
            : IComputeStage(device), source(std::move(input)), destination(output), destinationBuffer(buffer) {}
        ComputeStageType type() const override { return ComputeStageType::ROOTED_COLLECTIVE; }
        bool isCollectiveStage() const override { return true; }
        CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
        { return CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer; }
        bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
        StageDumpInfo buildDumpInfoImpl() const override { return {}; }
        bool execute(IDeviceContext *) override
        { throw std::logic_error("Uncontracted inline cohort route publication"); }
        const CohortRouteSource source;
        TensorBase *const destination;
        const BufferId destinationBuffer;
    };
}
