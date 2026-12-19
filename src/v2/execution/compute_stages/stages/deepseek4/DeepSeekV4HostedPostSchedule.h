/**
 * @file DeepSeekV4HostedPostSchedule.h
 * @brief Authenticate the original CPU service before contracting a DeepSeek-V4 post region.
 *
 * The in-grid acquire is legal only for the existing CPU publisher of the
 * exact mapped return. CPU protocol retirement can follow that publication;
 * neither retirement nor an unrelated CPU collective may become a hidden
 * predecessor of the live cooperative kernel.
 */
#pragma once

#include "execution/compute_stages/stages/MoECPUExpertShardRouteStage.h"
#include "execution/compute_stages/stages/MoEExpertDispatchStage.h"
#include "execution/compute_stages/stages/MoELocalExpertStage.h"
#include "execution/compute_stages/stages/MoEOverlayTicketConsumeStage.h"
#include "execution/compute_stages/stages/MoEOverlayTicketPublishStage.h"
#include "execution/compute_stages/stages/MoESparseReturnReduceStage.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"

#include <stdexcept>
#include <unordered_set>

namespace llaminar2::deepseek4
{
    /**
     * @brief Reuse the pre-existing CPU ancestry and exact opposing mapped ticket identities.
     * @param graph Original cold merged layer, not a follower graph or a replacement graph.
     * @param dispatch GPU publish role selected by the original ExpertOverlay declaration.
     * @param acquire GPU return consumer, already ordered after CPU protocol retirement.
     * @param cut Exact original pre-CPU native cutpoint.
     * @return Typed graph witnesses consumed by the ordinary hosted-region contraction authority.
     * @throws std::invalid_argument If the source graph doesn't already implement the original concurrent ticket chain.
     */
    [[nodiscard]] inline HostedMegakernelService bindOriginalHostedPostSchedule(ComputeGraph &graph,
        GraphNodeRef dispatch, GraphNodeRef acquire, GraphNodeRef cut)
    {
        const GraphComposer composer(graph);
        composer.requireMember(dispatch, "DeepSeek-V4 outbound ticket");
        composer.requireMember(acquire, "DeepSeek-V4 canonical ingress");
        composer.requireMember(cut, "DeepSeek-V4 original CPU service cut");
        const auto *const output = dynamic_cast<const MoEOverlayTicketPublishStage *>(graph.getNode(dispatch.name())->stage.get());
        const auto *const input = dynamic_cast<const MoEOverlayTicketConsumeStage *>(graph.getNode(acquire.name())->stage.get());
        if (!output || !input || !output->params().retained_hosted_dispatch ||
            !output->params().ticket_storage || !input->params().canonical_route_ticket_storage ||
            output->device() != input->device() || !input->device().is_cuda() ||
            output->params().layer_idx != input->params().layer_idx ||
            output->params().d_model != input->params().d_model || output->params().top_k != input->params().top_k ||
            output->params().bucket_rows != input->params().bucket_rows)
            throw std::invalid_argument("DeepSeek-V4 hosted post requires the original paired CUDA dispatch and canonical return");
        const auto *const returnTicket = input->params().canonical_route_ticket_storage.get();
        // FP32 materialization alone is not enough: a fixed-point producer
        // has already rounded and pre-folded its CPU routes before publishing.
        if (returnTicket->prefillFixedPointEnabled() || input->params().output_fixed_point_int32_bits)
            throw std::invalid_argument("DeepSeek-V4 hosted post requires exact per-slot FP32 publication and fold on both tiers");
        std::unordered_set<std::string> cpuNodes;
        std::vector<std::string> pending;
        const auto appendCPU = [&](const std::string &name) {
            if (graph.getNode(name)->device.is_cpu() && cpuNodes.insert(name).second) pending.push_back(name);
        };
        for (const auto &edge : graph.dependencyEdges(acquire.name())) appendCPU(edge.producer);
        if (pending.size() != 1u)
            throw std::invalid_argument("DeepSeek-V4 exact return has no unique original CPU completion edge");
        for (std::size_t n = 0; n < pending.size(); ++n)
            for (const auto &edge : graph.dependencyEdges(pending[n])) appendCPU(edge.producer);

        HostedMegakernelService witness{.dispatch = dispatch, .cutpoint = cut, .acquire = acquire};
        for (const auto &name : graph.getExecutionOrder())
        {
            if (!cpuNodes.contains(name)) continue;
            const auto *const stage = graph.getNode(name)->stage.get();
            if (stage->concurrentManualFailureRole() == ConcurrentManualFailureRole::DeviceIngressPublisher)
            {
                const MoEOverlayCanonicalRouteReturnTicketStorage *published = nullptr;
                if (const auto *local = dynamic_cast<const MoELocalExpertStage *>(stage))
                {
                    const auto &ticket = local->params().cpu_canonical_route_ticket_return;
                    if (ticket) published = ticket->storage.get();
                }
                else if (const auto *joint = dynamic_cast<const MoECPUExpertShardRouteStage *>(stage))
                    published = joint->originalCanonicalReturn();
                if (published != returnTicket || witness.return_publisher)
                    throw std::invalid_argument("DeepSeek-V4 hosted post cannot acquire a foreign CPU publication");
                witness.return_publisher = composer.ref(name);
            }
            if (const auto *retire = dynamic_cast<const MoESparseReturnReduceStage *>(stage);
                retire && retire->params().canonical_route_ticket_storage.get() != returnTicket)
                throw std::invalid_argument("DeepSeek-V4 hosted post cannot retire a different CPU return lease");
            witness.service.push_back(composer.ref(name));
        }
        if (witness.service.empty() || !witness.return_publisher || witness.service.back().name() != pending.front())
            throw std::invalid_argument("DeepSeek-V4 hosted post lost its original CPU service or retirement frontier");
        const auto &entry = witness.service.front();
        const auto *const entryStage = dynamic_cast<const MoEExpertDispatchStage *>(graph.getNode(entry.name())->stage.get());
        if (!entryStage || entryStage->params().ticket_storage != output->params().ticket_storage)
            throw std::invalid_argument("DeepSeek-V4 hosted post cannot wake a CPU dispatcher bound to another ticket");
        for (const auto &edge : graph.dependencyEdges(entry.name()))
            if (edge.producer != cut.name() && edge.producer != dispatch.name())
                witness.submission_fences.push_back(composer.ref(edge.producer));
        return witness;
    }
}
