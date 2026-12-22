/**
 * @file DeepSeekV4PostAttentionCut.h
 * @brief Typed original arithmetic and service roles of one composed DeepSeek-V4 layer.
 *
 * The model declares the two residual write frontiers and the output
 * projection producer. This utility walks only that original FFN ancestry;
 * compact state/attention are not inside it. Node type, not a string prefix,
 * authenticates every absorbed operation.
 */
#pragma once

#include "DeepSeekV4HostedPostSchedule.h"
#include "DeepSeekV4PostAttentionLowering.h"
#include "DeepSeekV4PrimitiveStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/MoEExpertComputeStage.h"
#include "execution/compute_stages/stages/MoEIntermediateShardPipeline.h"
#include "execution/compute_stages/stages/MoERoutingStage.h"
#include "execution/compute_stages/stages/ResidualAddStage.h"
#include "execution/compute_stages/stages/TPAllreduceStage.h"

namespace llaminar2::deepseek4
{
    /** @brief Original projection and residual roles. The graph owns all referenced stages. */
    struct OriginalAttentionProjectionCut
    {
        const TPAllreduceStage *sum = nullptr; ///< Outside both compute contractions.
        const DeepSeekV4PrimitiveStage *grouped = nullptr, *attentionWrite = nullptr, *raw = nullptr;
        const GEMMStage *output = nullptr;
    };

    /** @brief A borrowed cold declaration, only valid until contraction of these graph members. */
    struct OriginalPostAttentionCut : OriginalAttentionProjectionCut
    {
        std::vector<GraphNodeRef> local;
        GraphNodeRef terminal;
        const DeepSeekV4PrimitiveStage *ffnRead = nullptr, *ffnWrite = nullptr;
        const GEMMStage *mix = nullptr;
        const MoERoutingStage *router = nullptr;
        const MoEExpertComputeStage *routed = nullptr;
        std::shared_ptr<ICUDAMoEResidentShardSource> shard;
        const TPAllreduceStage *ffnSum = nullptr;
        const MoECanonicalRouteReduceStage *mappedReduction = nullptr; ///< Borrowed external consumer of raw slots.
        const SharedExpertFFNStage *shared = nullptr;
        const MoECanonicalRouteReduceStage *fold = nullptr;
        const ResidualAddStage *combine = nullptr;
        const MoEOverlayTicketPublishStage *dispatch = nullptr;
        const MoEOverlayTicketConsumeStage *acquire = nullptr;
        std::optional<HostedMegakernelService> service;
    };

    /**
     * @brief Authenticate the exact projection/HC chain independently of routed-expert placement.
     * @param graph Original participant DAG.
     * @param device Exact continuation participant.
     * @param frontiers Original projection, optional local native sum and HC write.
     * @param payload Physical sum operand declared independently by the original Wo producer.
     * @return Typed graph-owned roles. No collective is contracted here.
     * @throws std::invalid_argument For mismatched operands, placement or dependency edges.
     */
    [[nodiscard]] inline OriginalAttentionProjectionCut originalAttentionProjectionCut(ComputeGraph &graph,
        DeviceId device, const AttentionProjectionFrontier &frontiers,
        NativeRowPayload payload = NativeRowPayload::Tensor)
    {
        const GraphComposer composer(graph);
        for (const auto *ref : {&frontiers.grouped, &frontiers.projection, &frontiers.attentionWrite})
            composer.requireMember(*ref, "DeepSeek-V4 native post frontier");
        if (!device.is_cuda()) throw std::invalid_argument("DeepSeek-V4 native post requires its CUDA continuation");
        const auto expected = [&]<class Stage>(const GraphNodeRef &ref) -> const Stage * {
            const auto *const n = graph.getNode(ref.name());
            const auto *const s = dynamic_cast<const Stage *>(n->stage.get());
            if (!s || n->device != device || s->device() != device)
                throw std::invalid_argument("DeepSeek-V4 native post has foreign frontier " + ref.name());
            return s;
        };
        using Prim = DeepSeekV4PrimitiveStage;
        OriginalAttentionProjectionCut out;
        out.grouped = expected.template operator()<Prim>(frontiers.grouped);
        out.output = expected.template operator()<GEMMStage>(frontiers.projection);
        out.attentionWrite = expected.template operator()<Prim>(frontiers.attentionWrite);
        auto producer = frontiers.projection;
        const bool packed = payload == NativeRowPayload::PackedBF16Sum;
        if (packed && (!frontiers.sum || !frontiers.raw))
            throw std::invalid_argument("DeepSeek-V4 packed Wo requires the fused raw publisher and its native sum");
        if (frontiers.sum)
        {
            composer.requireMember(frontiers.sum, "DeepSeek-V4 output sum");
            out.sum = expected.template operator()<TPAllreduceStage>(frontiers.sum);
            producer = frontiers.sum;
            const auto &p = out.sum->params();
            const auto &b = out.output->getParams();
            if (!p.tp_ctx || !p.tp_ctx->isLocal() || p.tp_ctx->degree() <= 1 ||
                p.tp_ctx->backend() != CollectiveBackendType::NCCL || p.tensor != b.C || !p.tensor ||
                b.m <= 0 || b.n <= 0 || p.tensor->native_type() != TensorType::FP32 ||
                p.count != static_cast<std::size_t>(b.m) * b.n || p.precision != (packed ? "bf16" : "fp32") ||
                (p.live_rows ? p.live_rows->payload() != payload : packed) ||
                (packed && (p.arithmetic_policy != TPAllreduceArithmeticPolicy::NativeCollective ||
                    !p.live_rows->rows().countOwner() || p.live_rows->elementsPerRow() != static_cast<std::size_t>(b.n))) ||
                p.tensor_buffer_id != b.c_buffer_id || !p.sidebands.empty() || !p.sideband_workspace_bindings.empty() ||
                !graph.hasDependency(producer.name(), frontiers.projection.name()))
                throw std::invalid_argument("DeepSeek-V4 post requires the exact rank-local Wo producer image and output sum");
        }
        if (!std::holds_alternative<Prim::GroupedProjection>(out.grouped->getParams().operation) ||
            !std::holds_alternative<Prim::HCWrite>(out.attentionWrite->getParams().operation) ||
            !graph.hasDependency(frontiers.projection.name(), frontiers.grouped.name()) ||
            !graph.hasDependency(frontiers.attentionWrite.name(), producer.name()) ||
            (out.sum && graph.hasDependency(frontiers.attentionWrite.name(), frontiers.projection.name())))
            throw std::invalid_argument("DeepSeek-V4 native post requires the declared original projection/HC chain");
        if (frontiers.raw)
        {
            composer.requireMember(frontiers.raw, "DeepSeek-V4 counted raw store");
            out.raw = expected.template operator()<Prim>(frontiers.raw);
            if (!std::holds_alternative<Prim::RawStore>(out.raw->getParams().operation) ||
                !graph.hasDependency(frontiers.projection.name(), frontiers.raw.name()))
                throw std::invalid_argument("DeepSeek-V4 raw ring publication must precede its original local output projection");
        }
        const auto &h = std::get<Prim::HCWrite>(out.attentionWrite->getParams().operation);
        const auto &b = out.output->getParams();
        if ((out.sum || out.raw) &&
            (h.block.tensor != b.C || !b.C || b.C->native_type() != TensorType::FP32 ||
             h.block.byteOffset || h.hidden != b.n || h.block.buffer != b.c_buffer_id))
            throw std::invalid_argument("DeepSeek-V4 HC must consume the original FP32 output bank");
        return out;
    }

    /** @brief Authenticate a complete resident post region without expanding or reassigning its expert policy. */
    [[nodiscard]] inline OriginalPostAttentionCut originalPostAttentionCut(ComputeGraph &graph,
        DeviceId device, const PostAttentionFrontier &frontiers, bool verifier = false)
    {
        const GraphComposer composer(graph);
        composer.requireMember(frontiers.ffnWrite, "DeepSeek-V4 native FFN frontier");
        const auto *const terminal = graph.getNode(frontiers.ffnWrite.name());
        using Prim = DeepSeekV4PrimitiveStage;
        const auto *const ffn = dynamic_cast<const Prim *>(terminal->stage.get());
        if (!ffn || terminal->device != device || ffn->device() != device ||
            !std::holds_alternative<Prim::HCWrite>(ffn->getParams().operation))
            throw std::invalid_argument("DeepSeek-V4 native post requires its original local FFN write");
        OriginalPostAttentionCut out;
        out.terminal = frontiers.ffnWrite;
        out.ffnWrite = ffn;
        if (verifier && frontiers.mapped)
            throw std::invalid_argument("DeepSeek-V4 verifier FFN has no mapped CPU cohort");
        if (verifier && !frontiers.ffnSum)
        {
            composer.requireMember(frontiers.projection, "DeepSeek-V4 verifier output");
            composer.requireMember(frontiers.attentionWrite, "DeepSeek-V4 verifier attention write");
            const auto *attention = graph.getNode(frontiers.attentionWrite.name());
            out.attentionWrite = dynamic_cast<const Prim *>(attention->stage.get());
            if (frontiers.projectionSum || !out.attentionWrite || attention->device != device ||
                !std::holds_alternative<Prim::HCWrite>(out.attentionWrite->getParams().operation) ||
                !graph.hasDependency(frontiers.attentionWrite.name(), frontiers.projection.name()))
                throw std::invalid_argument("DeepSeek-V4 verifier FFN requires one local projected attention frontier");
        }
        else if (frontiers.ffnSum)
        {
            // wo_b has already been replaced by the original participant's
            // partial producer. Both real sums are outside this contraction.
            composer.requireMember(frontiers.ffnSum, "DeepSeek-V4 native FFN sum");
            composer.requireMember(frontiers.projectionSum, "DeepSeek-V4 native attention sum");
            composer.requireMember(frontiers.attentionWrite, "DeepSeek-V4 native attention HC write");
            const auto *const attention = graph.getNode(frontiers.attentionWrite.name());
            out.attentionWrite = dynamic_cast<const Prim *>(attention->stage.get());
            out.sum = dynamic_cast<const TPAllreduceStage *>(graph.getNode(frontiers.projectionSum.name())->stage.get());
            out.ffnSum = dynamic_cast<const TPAllreduceStage *>(graph.getNode(frontiers.ffnSum.name())->stage.get());
            const auto ffn_inputs = graph.dependencyEdges(frontiers.ffnSum.name());
            if (!out.attentionWrite || !std::holds_alternative<Prim::HCWrite>(out.attentionWrite->getParams().operation) ||
                !out.sum || !out.ffnSum || out.sum == out.ffnSum || out.sum->device() != device || out.ffnSum->device() != device ||
                attention->device != device || !graph.hasDependency(frontiers.attentionWrite.name(), frontiers.projectionSum.name()) ||
                (!frontiers.mapped && (!graph.hasDependency(frontiers.ffnWrite.name(), frontiers.ffnSum.name()) || ffn_inputs.size() != 1)))
                throw std::invalid_argument("DeepSeek-V4 F-shard post requires original ordered attention and FFN sum boundaries");
            if (frontiers.mapped)
            {
                // The raw slots and shared partial leave through separate graph
                // collectives. Neither the CPU ticket nor its return is local math.
                const auto &m = *frontiers.mapped;
                for (const auto *ref : {&m.fragments, &m.shared, &m.reduction, &m.combine})
                    composer.requireMember(*ref, "DeepSeek-V4 mapped FFN");
                out.terminal = m.fragments;
                out.shard = originalCUDAMappedShardSource(*graph.getNode(m.fragments.name())->stage);
                out.mappedReduction = dynamic_cast<const MoECanonicalRouteReduceStage *>(graph.getNode(m.reduction.name())->stage.get());
                const auto *combine = dynamic_cast<const ResidualAddStage *>(graph.getNode(m.combine.name())->stage.get());
                if (!out.shard || !out.mappedReduction || !combine || out.mappedReduction->device() != device ||
                    combine->device() != device || !graph.hasDependency(frontiers.ffnSum.name(), m.shared.name()) ||
                    !graph.hasDependency(m.combine.name(), frontiers.ffnSum.name()) ||
                    !graph.hasDependency(frontiers.ffnWrite.name(), m.combine.name()))
                    throw std::invalid_argument("DeepSeek-V4 mapped FFN lost its external reduction or shared branch");
                const auto &r = out.mappedReduction->params();
                const auto &source = out.shard->declaration();
                const auto &add = combine->declaration();
                if (!r.node_local_route_exchange || r.node_local_route_ownership != MoENodeLocalRouteOwnership::ContinuationCohort ||
                    r.canonical_route_layout != MoECanonicalRoutePublicationLayout::DenseOriginalRouteSlots ||
                    r.canonical_route_contributions != source.route_partials.tensor || !r.canonical_route_contributions ||
                    r.canonical_route_contributions_buffer_id != source.route_partials.id || r.seq_len != source.rows ||
                    r.top_k != source.top_k || r.output != add.residual || add.input != out.ffnSum->params().tensor ||
                    add.output != std::get<Prim::HCWrite>(ffn->getParams().operation).block.tensor)
                    throw std::invalid_argument("DeepSeek-V4 mapped FFN must reduce the original unweighted cohort slots");
            }
            else
            {
                out.terminal = composer.ref(ffn_inputs.front().producer);
                out.shard = originalCUDAUngatedShardSource(*graph.getNode(out.terminal.name())->stage);
            }
            if (!out.shard)
                throw std::invalid_argument("DeepSeek-V4 F-shard sum lost its original ungated local source");
        }
        else
            static_cast<OriginalAttentionProjectionCut &>(out) = originalAttentionProjectionCut(graph, device,
                {frontiers.grouped, frontiers.projection, frontiers.projectionSum, frontiers.attentionWrite});
        std::unordered_set<std::string> visited{frontiers.attentionWrite.name(), out.terminal.name()};
        std::vector<std::string> wave{out.terminal.name()};
        if (frontiers.mapped && visited.insert(frontiers.mapped->shared.name()).second)
            wave.push_back(frontiers.mapped->shared.name());
        for (std::size_t n = 0; n < wave.size(); ++n)
            for (const auto &edge : graph.dependencyEdges(wave[n]))
                if (visited.insert(edge.producer).second) wave.push_back(edge.producer);
        if (visited.contains(frontiers.grouped.name()) || visited.contains(frontiers.projection.name()) ||
            (out.sum && visited.contains(frontiers.projectionSum.name())))
            throw std::invalid_argument("DeepSeek-V4 FFN bypasses its original attention trunk write");
        if (!out.sum && !verifier)
        {
            visited.insert(frontiers.grouped.name());
            visited.insert(frontiers.projection.name());
        }
        const auto &order = graph.getExecutionOrder();
        GraphNodeRef dispatch, acquire, cut;
        bool shard_compute = out.mappedReduction != nullptr;
        for (const auto &name : order)
        {
            if (!visited.contains(name)) continue;
            const auto *const n = graph.getNode(name);
            if (n->device.is_cpu() && n->stage->isManualGraphBoundary()) continue;
            if (n->device != device || n->stage->device() != device || n->stage->isCollectiveStage() || n->stage->isManualGraphBoundary())
                throw std::invalid_argument("DeepSeek-V4 native post has no local implementation of frontier " + name);
            const auto ref = composer.ref(name);
            out.local.push_back(ref);
            if (n->heterogeneous_ticket_unit_contract)
            {
                if (cut || n->heterogeneous_ticket_unit_contract->disposition != GraphHeterogeneousTicketUnitDisposition::BeforeManualBoundary)
                    throw std::invalid_argument("DeepSeek-V4 native post has incompatible original CPU service cuts");
                if (out.mappedReduction && ref != out.terminal)
                    throw std::invalid_argument("DeepSeek-V4 mapped compute may retain only its original terminal cutpoint");
                if (!out.mappedReduction) cut = ref;
            }
            if (ref == frontiers.grouped || ref == frontiers.projection || ref == frontiers.attentionWrite || ref == out.terminal)
                continue;
            if (out.shard && isOriginalCUDAIntermediateShardCompute(*n->stage, *out.shard))
            {
                if (shard_compute) throw std::invalid_argument("DeepSeek-V4 native post repeats its F-shard compute role");
                shard_compute = true;
                continue;
            }
            const auto record = [&]<class Stage>(const Stage *&role) {
                const auto *typed = dynamic_cast<const Stage *>(n->stage.get());
                if (!typed) return false;
                if (role) throw std::invalid_argument("DeepSeek-V4 native post repeats original role at " + name);
                role = typed;
                return true;
            };
            if (record(out.dispatch)) dispatch = ref;
            else if (record(out.acquire)) acquire = ref;
            else if (!record(out.mix) && !record(out.ffnRead) && !record(out.router) && !record(out.routed) &&
                     !record(out.shared) && !record(out.fold) && !record(out.combine))
                throw std::invalid_argument("DeepSeek-V4 native post encountered unimplemented original role " + name);
        }
        if (!out.mix || !out.ffnRead || !std::holds_alternative<Prim::HCRead>(out.ffnRead->getParams().operation) ||
            !out.router || (out.shard ? (!shard_compute || !out.shared || out.routed || out.combine || out.fold || dispatch || acquire || cut)
                                      : !out.routed))
            throw std::invalid_argument("DeepSeek-V4 native post lost its original FFN mix/read/router/routed roles");
        if (dispatch || acquire || cut)
        {
            out.service = bindOriginalHostedPostSchedule(graph, dispatch, acquire, cut);
            if (out.service->service.size() + out.local.size() != visited.size())
                throw std::invalid_argument("DeepSeek-V4 native post has a CPU node outside its one original service");
        }
        else if (out.local.size() != visited.size())
            throw std::invalid_argument("DeepSeek-V4 native post cannot borrow undeclared CPU work");
        return out;
    }
}
