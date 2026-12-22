/**
 * @file LocalMegakernelLowering.cpp
 * @brief Implementation of declarative local-region contraction for megakernels.
 */

#include "LocalMegakernelLowering.h"
#include <stdexcept>
#include <unordered_set>

namespace llaminar2
{
    namespace
    {
        /** @return Qualified original member names, with distinct same-graph identity. */
        std::vector<std::string> requireMembers(const GraphComposer &composer, const LocalMegakernelRegionSpec &spec)
        {
            composer.requireMember(spec.terminal, "megakernel terminal");
            if (!spec.replacement)
            {
                throw std::invalid_argument(
                    "lowerLocalMegakernelRegion requires a non-null replacement stage");
            }
            if (spec.members.size() < 2u)
            {
                throw std::invalid_argument(
                    "lowerLocalMegakernelRegion requires at least two distinct region members");
            }

            std::vector<std::string> member_names;
            member_names.reserve(spec.members.size());
            std::unordered_set<std::string> seen;
            seen.reserve(spec.members.size());
            for (const auto &member : spec.members)
            {
                composer.requireMember(member, "megakernel member");
                if (!seen.insert(member.name()).second)
                {
                    throw std::invalid_argument(
                        "lowerLocalMegakernelRegion contains duplicate member '" + member.name() + "'");
                }
                member_names.push_back(member.name());
            }
            if (!seen.contains(spec.terminal.name()))
            {
                throw std::invalid_argument(
                    "lowerLocalMegakernelRegion terminal '" + spec.terminal.name() +
                    "' must be included in members");
            }

            return member_names;
        }
    } // namespace

    GraphNodeRef lowerLocalMegakernelRegion(ComputeGraph &graph, LocalMegakernelRegionSpec spec)
    {
        GraphComposer composer(graph);
        const auto member_names = requireMembers(composer, spec);
        const auto exports = graph.discoverLocalRegionExports(member_names, spec.terminal.name());
        const auto policy = spec.capture_policy.value_or(graph.defaultLocalRegionCapturePolicy());
        graph.replaceClosedLocalRegion(
            member_names,
            spec.terminal.name(),
            std::move(spec.replacement),
            exports,
            policy);
        return composer.ref(spec.terminal.name());
    }

    GraphNodeRef lowerHostedMegakernelRegion(ComputeGraph &graph, LocalMegakernelRegionSpec spec,
        HostedMegakernelService service)
    {
        GraphComposer composer(graph);
        const auto members = requireMembers(composer, spec);
        if (spec.capture_policy)
            throw std::invalid_argument("Resident hosted lowering owns its explicit CUDA ticket capture policy");
        composer.requireMember(service.dispatch, "resident ticket dispatch");
        composer.requireMember(service.cutpoint, "resident ticket cutpoint");
        composer.requireMember(service.acquire, "resident ticket acquire");
        composer.requireMember(service.return_publisher, "resident CPU return publisher");
        HostedLocalRegionTicket ticket{.dispatch = service.dispatch.name(), .cutpoint = service.cutpoint.name(),
            .acquire = service.acquire.name(), .return_publisher = service.return_publisher.name(),
            .service = {}, .submission_fences = {}};
        const auto appendNames = [&](const auto &nodes, auto &names, const char *role)
        {
            names.reserve(nodes.size());
            for (const auto &node : nodes)
            {
                composer.requireMember(node, role);
                names.push_back(node.name());
            }
        };
        appendNames(service.service, ticket.service, "resident CPU service");
        appendNames(service.submission_fences, ticket.submission_fences, "resident CPU submission predecessor");
        const auto exports = graph.discoverLocalRegionExports(members, spec.terminal.name());
        graph.replaceHostedLocalRegion(members, spec.terminal.name(), std::move(spec.replacement), exports, ticket);
        return composer.ref(spec.terminal.name());
    }

} // namespace llaminar2
