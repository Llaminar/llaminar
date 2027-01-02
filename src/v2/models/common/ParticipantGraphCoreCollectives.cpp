/**
 * @file ParticipantGraphCoreCollectives.cpp
 * @brief Model-neutral TP allreduce, disjoint-owner slot allreduce, and terminal logits collectives.
 */

#include "ParticipantGraphCore.h"
#include "../../collective/ILocalTPContext.h"
#include "../../collective/ITPContext.h"
#include "../../execution/compute_stages/ComputeStageFactory.h"
#include "../../execution/compute_stages/stages/NativeVocabularyAllGatherStage.h"
#include "../../execution/compute_stages/stages/TPAllreduceStage.h"
#include "../../utils/Logger.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace llaminar2
{
    MTPTerminalLogitsCollective ParticipantGraphCore::terminalLogitsCollective(
        bool column_parallel) const
    {
        return resolveMTPTerminalLogitsCollective({
            .layout = column_parallel ? MTPTerminalLogitsLayout::VocabularyShardPerParticipant
                                      : MTPTerminalLogitsLayout::FullVocabularyPerParticipant,
            .sidecar_produces_logits = true,
            .spans_multiple_global_ranks = mpi_ctx_ && mpi_ctx_->world_size() > 1,
            .native_local_gpu_tp = config_.hasNativeLocalVocabularyGather(),
        });
    }

    std::string ParticipantGraphCore::addTerminalLogitsCollectiveToGraph(
        ComputeGraph &graph,
        const std::string &dependency_node,
        const TerminalLogitsCollectiveRequest &request) const
    {
        switch (request.collective)
        {
        case MTPTerminalLogitsCollective::None:
            return dependency_node;
        case MTPTerminalLogitsCollective::GlobalVocabularyAllGather:
        {
            AllGatherStage::Params params;
            params.local_input = request.local_logits;
            params.full_output = request.full_logits;
            params.mpi_ctx = mpi_ctx_.get();
            if (request.device.is_cpu() && config_.tp_ctx && config_.tp_ctx->degree() > 1)
                params.tp_ctx = config_.tp_ctx;
            params.actual_seq_len = request.rows.capacity();
            params.domain = nullptr;
            params.input_buffer_id = request.input_id;
            params.output_buffer_id = request.output_id;
            graph.addNode(request.stage_name, ComputeStageFactory::createAllGather(params), request.device);
            break;
        }
        case MTPTerminalLogitsCollective::NativeLocalVocabularyAllGather:
        {
            auto *tp = dynamic_cast<ILocalTPContext *>(config_.tp_ctx);
            if (!tp)
                throw std::invalid_argument("Native terminal vocabulary gather requires its declared local context");
            if (const auto *assignment = config_.getAssignment(); assignment &&
                (assignment->vocab_count != config_.vocab_local ||
                 assignment->vocab_start != config_.tp_device_idx * config_.vocab_local))
                throw std::invalid_argument("Native terminal vocabulary gather requires equal communicator-ordered shards");
            NativeVocabularyAllGatherStage::Params params;
            params.device_id = request.device;
            params.tp_ctx = tp;
            params.local_logits = request.local_logits;
            params.full_logits = request.full_logits;
            params.rows = request.rows;
            params.local_vocabulary = config_.vocab_local;
            params.vocabulary = config_.vocab_size;
            params.participant = config_.tp_device_idx;
            params.input_id = request.input_id;
            params.output_id = request.output_id;
            params.payload_mode = request.compact_shard_argmax
                                      ? (request.compact_shard_argmax_top2
                                             ? NativeVocabularyAllGatherStage::PayloadMode::ShardArgmaxTop2Quads
                                             : NativeVocabularyAllGatherStage::PayloadMode::ShardArgmaxPairs)
                                      : NativeVocabularyAllGatherStage::PayloadMode::FullVocabulary;
            params.stage_name = request.stage_name;
            graph.addNode(request.stage_name, std::make_unique<NativeVocabularyAllGatherStage>(params), request.device);
            break;
        }
        }
        graph.addDependency(request.stage_name, dependency_node);
        return request.stage_name;
    }

    TensorBase *ParticipantGraphCore::graphLMHeadOutput(
        bool column_parallel) const
    {
        if (terminalLogitsCollective(column_parallel) != MTPTerminalLogitsCollective::None)
            return buffers_.logits;
        return column_parallel ? buffers_.logits_local : buffers_.logits;
    }

    const TPDomain *ParticipantGraphCore::getDomainForLayer(int layer_idx, bool is_attention) const
    {
        if (!config_.multi_domain_tp_config)
            return nullptr;
        return config_.multi_domain_tp_config->domainForLayer(layer_idx, is_attention);
    }

    bool ParticipantGraphCore::needsTPAllreduce() const
    {
        if (!config_.dense_tp_enabled)
            return false;
        if (config_.tp_ctx && config_.tp_ctx->degree() > 1)
            return true;
        if (mpi_ctx_ && mpi_ctx_->world_size() > 1)
            return true;
        return false;
    }

    ParticipantGraphCore::TPAllreducePlan ParticipantGraphCore::resolveTPAllreducePlan(
        const TensorBase *buffer,
        size_t count,
        DeviceId device,
        const std::optional<std::string> &precision_override,
        std::optional<ForwardExecutionPhase> phase_override) const
    {
        TPAllreducePlan plan{
            .arithmetic_policy = TPAllreduceArithmeticPolicy::NativeCollective,
            .transport_precision = precision_override.value_or(
                config_.getAllreducePrecision()),
        };

        if (phase_override &&
            *phase_override != ForwardExecutionPhase::Prefill &&
            *phase_override != ForwardExecutionPhase::Decode)
            throw std::invalid_argument("TP arithmetic requires an explicit supported forward phase");
        const bool decode = phase_override ? *phase_override == ForwardExecutionPhase::Decode
                                           : forwardPhaseAllowsDecodeTopology();
        if (!decode)
            return plan;

        if (!config_.tp_ctx || !config_.tp_ctx->isLocal() ||
            config_.tp_ctx->degree() <= 2)
        {
            return plan;
        }

        const auto backend = config_.tp_ctx->backend();
        const bool native_gpu_transport =
            backend == CollectiveBackendType::NCCL ||
            backend == CollectiveBackendType::RCCL;
        if (!device.is_gpu() || !native_gpu_transport)
        {
            throw std::logic_error(
                "[ParticipantGraphCore] Decode TP degree greater than two requires "
                "a canonical rank-order implementation for its declared "
                "device/backend topology");
        }

        const size_t row_elements = buffer ? buffer->cols() : 0u;
        if (!buffer || buffer->native_type() != TensorType::FP32 ||
            row_elements == 0u || count == 0u ||
            count % row_elements != 0u)
        {
            throw std::logic_error(
                "[ParticipantGraphCore] Canonical decode TP reduction requires a "
                "non-empty integral FP32 row matrix");
        }

        plan.arithmetic_policy = TPAllreduceArithmeticPolicy::CanonicalRankOrder;
        plan.transport_precision = "fp32";
        return plan;
    }

    std::unique_ptr<IComputeStage> ParticipantGraphCore::createTPAllreduceStage(
        TensorBase *buffer,
        size_t count,
        DeviceId device,
        int layer_idx,
        bool is_attention,
        const std::string &stage_name,
        std::optional<BufferId> tensor_buffer_id,
        std::vector<TPAllreduceSidebandWorkspaceBinding> sideband_workspace_bindings,
        std::optional<std::string> precision_override,
        std::optional<NativeAllreduceRequestRows> request_rows,
        std::optional<ForwardExecutionPhase> phase_override,
        std::optional<NativeCollectiveRows> live_rows_override) const
    {
        if (request_rows && (!config_.tp_ctx || !config_.tp_ctx->isLocal() ||
                             (config_.tp_ctx->backend() != CollectiveBackendType::NCCL &&
                              config_.tp_ctx->backend() != CollectiveBackendType::RCCL)))
            throw std::invalid_argument("Request-row TP sums require the declared native LocalTP implementation");

        if (config_.tp_ctx && config_.tp_ctx->degree() > 1)
        {
            LOG_TRACE("[ParticipantGraphCore] Creating TPAllreduceStage: degree="
                      << config_.tp_ctx->degree()
                      << " device_idx=" << config_.tp_device_idx
                      << " count=" << count
                      << " backend=" << static_cast<int>(config_.tp_ctx->backend())
                      << " local=" << config_.tp_ctx->isLocal()
                      << " stage_name=" << stage_name);

            TPAllreduceStage::Params params;
            params.device_id = device;
            params.tp_ctx = config_.tp_ctx;
            params.tensor = buffer;
            params.count = count;
            params.stage_name = stage_name;
            const TPAllreducePlan arithmetic_plan =
                resolveTPAllreducePlan(
                    buffer,
                    count,
                    device,
                    precision_override,
                    phase_override);
            params.arithmetic_policy = arithmetic_plan.arithmetic_policy;
            params.precision = arithmetic_plan.transport_precision;
            params.tensor_buffer_id = tensor_buffer_id;
            params.sideband_device_index = config_.tp_device_idx;
            params.sideband_workspace_bindings = std::move(sideband_workspace_bindings);
            params.request_rows = std::move(request_rows);

            const auto backend = config_.tp_ctx->backend();
            if (!phase_override && config_.tp_ctx->isLocal() &&
                (backend == CollectiveBackendType::NCCL || backend == CollectiveBackendType::RCCL))
            {
                if (live_rows_override && !params.request_rows)
                    params.live_rows = std::move(live_rows_override);
                else if (buffer && buffer->cols() > 0 && count % buffer->cols() == 0)
                {
                    const auto rows = prefillCollectiveRows(device, static_cast<int>(count / buffer->cols()));
                    if (rows && !params.request_rows)
                        params.live_rows.emplace(*rows, buffer->cols());
                }
            }

            return std::make_unique<TPAllreduceStage>(params);
        }

        if (mpi_ctx_ && mpi_ctx_->world_size() > 1)
        {
            LOG_DEBUG("[ParticipantGraphCore] Creating AllreduceStage (legacy MPI): world_size="
                      << mpi_ctx_->world_size()
                      << " rank=" << mpi_ctx_->rank()
                      << " count=" << count);

            AllreduceStage::Params params;
            params.device_id = device;
            params.mpi_ctx = mpi_ctx_.get();
            params.buffer = buffer;
            params.count = count;
            params.collective_ctx = nullptr;
            params.domain = getDomainForLayer(layer_idx, is_attention);

            return ComputeStageFactory::createAllreduce(params);
        }

        LOG_WARN("[ParticipantGraphCore] createTPAllreduceStage called but no TP active");
        return nullptr;
    }

    std::unique_ptr<IComputeStage>
    ParticipantGraphCore::createDisjointOwnerSlotAllreduceStage(
        TensorBase *buffer,
        size_t count,
        DeviceId device,
        const std::string &stage_name,
        std::optional<BufferId> tensor_buffer_id,
        std::vector<TPAllreduceSidebandWorkspaceBinding> sideband_workspace_bindings) const
    {
        if (!config_.tp_ctx || !config_.tp_ctx->isLocal() ||
            config_.tp_ctx->degree() <= 1)
        {
            throw std::logic_error(
                "[ParticipantGraphCore] Disjoint-owner slot allreduce requires an active LocalTP domain");
        }

        const auto backend = config_.tp_ctx->backend();
        if (!device.is_gpu() ||
            (backend != CollectiveBackendType::NCCL &&
             backend != CollectiveBackendType::RCCL))
        {
            throw std::logic_error(
                "[ParticipantGraphCore] Disjoint-owner slot allreduce requires a native GPU collective backend");
        }
        if (!buffer || buffer->native_type() != TensorType::FP32 ||
            count == 0u || count > buffer->numel())
        {
            throw std::logic_error(
                "[ParticipantGraphCore] Disjoint-owner slot allreduce requires a non-empty in-bounds FP32 element prefix");
        }

        TPAllreduceStage::Params params;
        params.device_id = device;
        params.tp_ctx = config_.tp_ctx;
        params.tensor = buffer;
        params.count = count;
        params.stage_name = stage_name;
        params.precision = "fp32";
        params.arithmetic_policy = TPAllreduceArithmeticPolicy::NativeCollective;
        params.tensor_buffer_id = tensor_buffer_id;
        params.sideband_device_index = config_.tp_device_idx;
        params.sideband_workspace_bindings = std::move(sideband_workspace_bindings);
        return std::make_unique<TPAllreduceStage>(std::move(params));
    }

} // namespace llaminar2
