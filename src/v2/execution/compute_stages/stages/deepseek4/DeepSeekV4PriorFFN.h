/**
 * @file DeepSeekV4PriorFFN.h
 * @brief Authenticate a completed FFN's input edges before contracting its HC write.
 *
 * A dense shard publishes one sum. A mapped cohort instead publishes a shared
 * sum and an ordered routed broadcast. The latter must meet in the original
 * FP32 order, without materializing ATTN_PROJ between the add and HC write.
 */
#pragma once

#include "DeepSeekV4InlineSum.h"
#include "DeepSeekV4PrimitiveStage.h"
#include "../ResidualAddStage.h"
#include "../CohortRoutePublication.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/local_execution/graph/GraphComposer.h"
#include "tensors/Tensors.h"

#include <optional>
#include <stdexcept>

namespace llaminar2::deepseek4
{
    /** @brief The HC block is either the complete reduction or the shared (first) operand. */
    struct PriorFFN
    {
        DeepSeekV4PrimitiveStage::HCWrite write;
        std::optional<FloatBinding> routed;
        std::optional<CohortRouteSource> cohort{};
        std::optional<InlineSum> sum{}; ///< Declared inline: write.block still holds this participant's partial.
        std::optional<InlineSum> bankSum{}; ///< Packed prefill form of the same declaration.

        /** @brief Include only the declared single-consumer collective. Its
         * ticket reduction and the shared SUM stay outside the contraction. */
        static void appendCombine(ComputeGraph &graph, const GraphNodeRef &combine, std::vector<GraphNodeRef> &members)
        {
            if (!combine) return;
            const GraphComposer composer(graph);
            composer.requireMember(combine, "DeepSeek-V4 prior mapped combine");
            for (const auto &name : graph.getNode(combine.name())->dependencies)
                if (dynamic_cast<const CohortRoutePublication *>(graph.getNode(name)->stage.get()))
                    members.push_back(composer.ref(name));
            members.push_back(combine);
        }

        /** @brief A captured binding cannot switch transports, ranks or borrowed inboxes. */
        void verify(DeviceId device, const CohortRouteBroadcast &bound, const PeerPushBinding &boundSum,
            const PeerPushBankBinding &boundBank) const
        {
            if (bankSum) bankSum->verify(device, boundBank.peer);
            if (sum) sum->verify(device, boundSum);
            if (!cohort) return;
            const auto now = cohort->bind(device);
            if (now.slots != bound.slots || now.direct.endpoints != bound.direct.endpoints ||
                now.direct.abort != bound.direct.abort || now.direct.layout.blocks != bound.direct.layout.blocks ||
                now.direct.layout.participants != bound.direct.layout.participants ||
                now.mapped.control != bound.mapped.control || now.mapped.payload != bound.mapped.payload ||
                now.mapped.peers != bound.mapped.peers || now.mapped.local_peer != bound.mapped.local_peer ||
                now.mapped.element_capacity != bound.mapped.element_capacity)
                throw std::logic_error("DeepSeek-V4 captured route broadcast changed endpoint");
        }

        /** @brief Hash the declaration during topology discovery, then the sealed
         * endpoint after launch preparation. The root's slot tensor may have no
         * device storage until the producer is prepared. Never bind it while
         * computing a cold signature. Prepared callers verify the original leases
         * and communicator before hashing their captured operands. */
        template<class Mix> void signature(Mix mix, const CohortRouteBroadcast &bound) const
        {
            if (!cohort) return;
            cohort->signature(mix);
            mix(bound.present());
            if (!bound.present()) return;
            const auto address = [&](const auto *p) { mix(reinterpret_cast<std::uintptr_t>(p)); };
            address(bound.slots); address(bound.direct.endpoints); address(bound.direct.abort);
            mix(bound.direct.layout.blocks); mix(bound.direct.layout.participants);
            address(bound.mapped.control); address(bound.mapped.payload); address(bound.mapped.peers);
            address(bound.mapped.local_peer); mix(bound.mapped.element_capacity);
        }

        /** @brief Resolve only the declared edges. Never read a live count or infer a
         * cohort from node names. Reject partial cuts before mutating the graph. */
        [[nodiscard]] static PriorFFN bind(ComputeGraph &graph, DeviceId device, RowExtent extent,
            const GraphNodeRef &prior, const GraphNodeRef &mappedCombine)
        {
            using Stage = DeepSeekV4PrimitiveStage;
            const GraphComposer composer(graph);
            composer.requireMember(prior, "DeepSeek-V4 preceding FFN write");
            const auto *node = graph.getNode(prior.name());
            const auto *stage = dynamic_cast<const Stage *>(node->stage.get());
            const auto *hc = stage ? std::get_if<Stage::HCWrite>(&stage->getParams().operation) : nullptr;
            if (!hc || node->device != device || stage->device() != device || node->dependencies.size() != 1)
                throw std::invalid_argument("DeepSeek-V4 needs one preceding FFN publication on the same participant");
            const auto &rows = stage->getParams().rows;
            const auto *live = rows.liveRows ? std::get_if<NativeIntInput>(&rows.liveRows->value) : nullptr;
            if (rows.capacity != extent.rows || (extent.liveRows ?
                !live || live->owner != device || live->capacity != 1 || live->data != extent.liveRows : rows.liveRows.has_value()))
                throw std::invalid_argument("DeepSeek-V4 preceding FFN has a foreign row owner");
            if (!mappedCombine)
            {
                const auto *producer = graph.getNode(node->dependencies.front());
                if (!producer || dynamic_cast<const ResidualAddStage *>(producer->stage.get()))
                    throw std::invalid_argument("DeepSeek-V4 prior FFN cannot omit its mapped combine");
                const auto *sum = dynamic_cast<const TPAllreduceStage *>(producer->stage.get());
                return {*hc, std::nullopt, std::nullopt, InlineSum::of(sum), InlineSum::ofBank(sum)};
            }

            composer.requireMember(mappedCombine, "DeepSeek-V4 prior mapped combine");
            const auto *addNode = graph.getNode(mappedCombine.name());
            const auto *combine = dynamic_cast<const ResidualAddStage *>(addNode->stage.get());
            if (!combine || addNode->device != device || combine->device() != device ||
                node->dependencies.front() != mappedCombine.name() || addNode->dependencies.size() != 2 ||
                graph.directConsumersOf(mappedCombine.name()).size() != 1)
                throw std::invalid_argument("DeepSeek-V4 prior mapped combine must join both publications for exactly its HC write");

            // The post cut already authenticated the shared sum and ordered routed
            // broadcast. Drop only the intermediate write, not either producer.
            const auto &add = combine->declaration();
            const auto *shared = dynamic_cast<const TensorBase *>(add.input);
            const auto *routes = dynamic_cast<const TensorBase *>(add.residual);
            if (!shared || !routes || shared == routes || !add.input_buffer_id || !add.residual_buffer_id ||
                add.input_buffer_id == add.residual_buffer_id || shared->native_type() != TensorType::FP32 ||
                routes->native_type() != TensorType::FP32 || add.output != hc->block.tensor ||
                add.output_buffer_id != hc->block.buffer || hc->block.byteOffset ||
                add.num_elements != static_cast<std::size_t>(extent.rows) * hc->hidden ||
                shared->numel() < add.num_elements || routes->numel() < add.num_elements)
                throw std::invalid_argument("DeepSeek-V4 prior mapped combine lost its original FP32 inputs or HC destination");
            // Arena bindings borrow mutable roots; both are read-only input leases.
            auto publication = *hc;
            publication.block = FloatBinding(*const_cast<TensorBase *>(shared), *add.input_buffer_id);
            std::optional<CohortRouteSource> source;
            for (const auto &name : addNode->dependencies)
            {
                const auto *edge = graph.getNode(name);
                const auto *broadcast = dynamic_cast<const CohortRoutePublication *>(edge->stage.get());
                if (!broadcast) continue;
                const auto &s = broadcast->source;
                if (source || edge->device != device || broadcast->device() != device ||
                    broadcast->destination != routes || broadcast->destinationBuffer != *add.residual_buffer_id ||
                    graph.directConsumersOf(name).size() != 1 || edge->dependencies.size() != 1 ||
                    s.rows != extent.rows || s.width != hc->hidden || s.topK <= 0 ||
                    (s.participant == s.root) != bool(s.slots) ||
                    (s.slots && (s.slots == shared || s.slots == routes || s.slots == hc->trunk.tensor ||
                        s.slots->native_type() != TensorType::FP32 || s.slots->numel() / s.topK < add.num_elements)))
                    throw std::invalid_argument("DeepSeek-V4 cannot detach an inline rooted route publication");
                source = s;
            }
            if (source) return {publication, std::nullopt, std::move(source)};
            return {publication, FloatBinding(*const_cast<TensorBase *>(routes), *add.residual_buffer_id)};
        }
    };
} // namespace llaminar2::deepseek4
