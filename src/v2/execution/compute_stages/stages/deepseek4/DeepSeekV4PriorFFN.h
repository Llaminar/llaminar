/**
 * @file DeepSeekV4PriorFFN.h
 * @brief Authenticate a completed FFN's input edges before contracting its HC write.
 *
 * A dense shard publishes one sum. A mapped cohort instead publishes a shared
 * sum and an ordered routed broadcast. The latter must meet in the original
 * FP32 order, without materializing ATTN_PROJ between the add and HC write.
 */
#pragma once

#include "DeepSeekV4PrimitiveStage.h"
#include "../ResidualAddStage.h"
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
                return {*hc, std::nullopt};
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
            return {publication, FloatBinding(*const_cast<TensorBase *>(routes), *add.residual_buffer_id)};
        }
    };
} // namespace llaminar2::deepseek4
