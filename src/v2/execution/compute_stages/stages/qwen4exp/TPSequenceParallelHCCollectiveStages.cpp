/**
 * @file TPSequenceParallelHCCollectiveStages.cpp
 * @brief Implementation of row-sharded PeerPush collective stages for QFN Sequence-Parallel HC.
 */
#include "execution/compute_stages/stages/qwen4exp/TPSequenceParallelHCCollectiveStages.h"

#include "models/qwen4exp/Qwen4ExpSequenceParallelHCPolicy.h"
#include "tensors/TensorClasses.h"
#include "utils/FNV1a.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <stdexcept>

namespace llaminar2
{
    namespace
    {
        bool supportsGPUComputeBackend(ComputeBackendType backend) noexcept
        {
            switch (backend)
            {
#ifdef HAVE_CUDA
            case ComputeBackendType::GPU_CUDA:
                return true;
#endif
#ifdef HAVE_ROCM
            case ComputeBackendType::GPU_ROCM:
                return true;
#endif
            default:
                return false;
            }
        }

        void requireFP32TensorBytes(
            const TensorBase *tensor,
            std::size_t byte_offset,
            std::size_t required_bytes,
            const char *stage_label,
            const char *role_label)
        {
            if (!tensor || tensor->native_type() != TensorType::FP32)
            {
                throw std::invalid_argument(
                    std::string(stage_label) + ": " + role_label + " must be a non-null FP32 tensor");
            }
            if ((byte_offset % sizeof(float)) != 0u ||
                byte_offset > tensor->size_bytes() ||
                required_bytes > (tensor->size_bytes() - byte_offset))
            {
                throw std::invalid_argument(
                    std::string(stage_label) + ": " + role_label + " extent exceeds tensor capacity");
            }
        }
    } // namespace

    // =========================================================================
    // PeerPushReduceScatterRowsStage
    // =========================================================================

    PeerPushReduceScatterRowsStage::PeerPushReduceScatterRowsStage(Params params)
        : IComputeStage(params.device_id), params_(std::move(params))
    {
        if (!params_.device_id.is_gpu() || !params_.tp_ctx || params_.tp_ctx->degree() < 2 ||
            params_.participant_device_index < 0 || params_.participant_device_index >= params_.tp_ctx->degree() ||
            params_.rows == 0u || params_.columns == 0u)
        {
            throw std::invalid_argument("PeerPushReduceScatterRowsStage requires valid GPU LocalTP context and geometry");
        }
        const std::size_t local_cap = static_cast<std::size_t>(
            qwen4ExpSPLocalRowCapacity(static_cast<int>(params_.rows), params_.tp_ctx->degree()));
        requireFP32TensorBytes(
            params_.input, 0u, params_.rows * params_.columns * sizeof(float),
            "PeerPushReduceScatterRowsStage", "input");
        requireFP32TensorBytes(
            params_.output, params_.output_byte_offset, local_cap * params_.columns * sizeof(float),
            "PeerPushReduceScatterRowsStage", "output");
    }

    bool PeerPushReduceScatterRowsStage::supportsBackend(ComputeBackendType backend) const
    {
        return supportsGPUComputeBackend(backend);
    }

    bool PeerPushReduceScatterRowsStage::isGraphCapturable() const
    {
        return params_.device_id.is_gpu() &&
               params_.tp_ctx != nullptr &&
               params_.tp_ctx->degree() >= 2 &&
               params_.tp_ctx->supportsPeerPushRowShardedOnStream() &&
               params_.input != nullptr &&
               params_.output != nullptr &&
               params_.rows > 0u &&
               params_.columns > 0u &&
               params_.participant_device_index >= 0 &&
               params_.participant_device_index < params_.tp_ctx->degree();
    }

    StageBufferRequirements PeerPushReduceScatterRowsStage::getBufferRequirements() const
    {
        StageBufferRequirements req;
        req.addInput("input", params_.input->shape(), BufferTensorType::FP32);
        req.addInout("output", params_.output->shape(), BufferTensorType::FP32);
        return req;
    }

    StageBufferContract PeerPushReduceScatterRowsStage::bufferContract() const
    {
        StageBufferContract contract;
        if (params_.input_buffer_id)
            contract.addInput(*params_.input_buffer_id);
        if (params_.output_buffer_id)
            contract.addPreallocatedInOut(*params_.output_buffer_id);
        return contract;
    }

    bool PeerPushReduceScatterRowsStage::execute(IDeviceContext *ctx)
    {
        if (!ctx || ctx->deviceId() != device())
            throw std::logic_error("PeerPushReduceScatterRowsStage device context mismatch");
        const auto execution = gpuExecution();
        execution.requirePreparedInput(params_.input);
        execution.requirePreparedOutput(params_.output);

        const auto *send_ptr = static_cast<const float *>(params_.input->gpu_data_ptr());
        auto *recv_ptr = reinterpret_cast<float *>(
            static_cast<std::uint8_t *>(params_.output->gpu_data_ptr()) + params_.output_byte_offset);
        if (!send_ptr || !recv_ptr)
        {
            LOG_ERROR("PeerPushReduceScatterRowsStage (" << name() << "): null device storage pointer");
            return false;
        }

        const bool ok = params_.tp_ctx->peerPushReduceScatterRowsOnStream(
            send_ptr,
            recv_ptr,
            params_.live_rows_device,
            params_.rows,
            params_.columns,
            params_.via_fp16,
            params_.participant_device_index,
            execution.nativeStream(),
            name());
        if (!ok)
        {
            LOG_ERROR("PeerPushReduceScatterRowsStage (" << name() << "): enqueue failed");
            return false;
        }
        execution.publish(params_.output);
        PerfStatsCollector::addCounter(
            "qfn_sp_hc",
            "peer_push_reduce_scatter_rows_launched",
            1.0,
            "graph_capture",
            device().toString(),
            {{"via_fp16", params_.via_fp16 ? "1" : "0"}});
        return true;
    }

    StageDumpInfo PeerPushReduceScatterRowsStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;
        info.addInput("input", params_.input, params_.rows, params_.columns);
        info.addScalarInt("rows", static_cast<std::int64_t>(params_.rows));
        info.addScalarInt("columns", static_cast<std::int64_t>(params_.columns));
        info.addScalarInt("via_fp16", params_.via_fp16 ? 1 : 0);
        info.addScalarInt("output_byte_offset", static_cast<std::int64_t>(params_.output_byte_offset));
        return info;
    }

    std::uint64_t PeerPushReduceScatterRowsStage::graphCaptureVariantSignature() const
    {
        std::uint64_t h = kFNV1a64OffsetBasis ^ 0x50505253524f5753ull;
        auto mix = [&](std::uint64_t v) { h = (h ^ v) * kFNV1a64Prime; };
        mix(static_cast<std::uint64_t>(params_.participant_device_index));
        mix(static_cast<std::uint64_t>(params_.tp_ctx ? params_.tp_ctx->degree() : 0));
        mix(reinterpret_cast<std::uintptr_t>(params_.input));
        mix(reinterpret_cast<std::uintptr_t>(params_.output));
        mix(static_cast<std::uint64_t>(params_.output_byte_offset));
        mix(static_cast<std::uint64_t>(params_.rows));
        mix(static_cast<std::uint64_t>(params_.columns));
        mix(reinterpret_cast<std::uintptr_t>(params_.live_rows_device));
        mix(static_cast<std::uint64_t>(params_.via_fp16));
        return h ? h : 1u;
    }

    // =========================================================================
    // PeerPushAllGatherRowsFP32Stage
    // =========================================================================

    PeerPushAllGatherRowsFP32Stage::PeerPushAllGatherRowsFP32Stage(Params params)
        : IComputeStage(params.device_id), params_(std::move(params))
    {
        if (!params_.device_id.is_gpu() || !params_.tp_ctx || params_.tp_ctx->degree() < 2 ||
            params_.participant_device_index < 0 || params_.participant_device_index >= params_.tp_ctx->degree() ||
            params_.rows == 0u || params_.columns == 0u)
        {
            throw std::invalid_argument("PeerPushAllGatherRowsFP32Stage requires valid GPU LocalTP context and geometry");
        }
        const std::size_t local_cap = static_cast<std::size_t>(
            qwen4ExpSPLocalRowCapacity(static_cast<int>(params_.rows), params_.tp_ctx->degree()));
        requireFP32TensorBytes(
            params_.input, params_.input_byte_offset, local_cap * params_.columns * sizeof(float),
            "PeerPushAllGatherRowsFP32Stage", "input");
        requireFP32TensorBytes(
            params_.output, 0u, params_.rows * params_.columns * sizeof(float),
            "PeerPushAllGatherRowsFP32Stage", "output");
    }

    bool PeerPushAllGatherRowsFP32Stage::supportsBackend(ComputeBackendType backend) const
    {
        return supportsGPUComputeBackend(backend);
    }

    bool PeerPushAllGatherRowsFP32Stage::isGraphCapturable() const
    {
        return params_.device_id.is_gpu() &&
               params_.tp_ctx != nullptr &&
               params_.tp_ctx->degree() >= 2 &&
               params_.tp_ctx->supportsPeerPushRowShardedOnStream() &&
               params_.input != nullptr &&
               params_.output != nullptr &&
               params_.rows > 0u &&
               params_.columns > 0u &&
               params_.participant_device_index >= 0 &&
               params_.participant_device_index < params_.tp_ctx->degree();
    }

    StageBufferRequirements PeerPushAllGatherRowsFP32Stage::getBufferRequirements() const
    {
        StageBufferRequirements req;
        if (params_.input == params_.output)
        {
            req.addInout("tensor", params_.output->shape(), BufferTensorType::FP32);
        }
        else
        {
            req.addInput("input", params_.input->shape(), BufferTensorType::FP32);
            req.addOutput("output", params_.output->shape(), BufferTensorType::FP32);
        }
        return req;
    }

    StageBufferContract PeerPushAllGatherRowsFP32Stage::bufferContract() const
    {
        StageBufferContract contract;
        if (params_.input_buffer_id && params_.output_buffer_id &&
            *params_.input_buffer_id == *params_.output_buffer_id)
        {
            contract.addPreallocatedInOut(*params_.output_buffer_id);
            return contract;
        }
        if (params_.input_buffer_id)
            contract.addInput(*params_.input_buffer_id);
        if (params_.output_buffer_id)
            contract.addOutput(*params_.output_buffer_id);
        return contract;
    }

    bool PeerPushAllGatherRowsFP32Stage::execute(IDeviceContext *ctx)
    {
        if (!ctx || ctx->deviceId() != device())
            throw std::logic_error("PeerPushAllGatherRowsFP32Stage device context mismatch");
        const auto execution = gpuExecution();
        execution.requirePreparedInput(params_.input);
        execution.requirePreparedOutput(params_.output);

        const auto *send_ptr = reinterpret_cast<const float *>(
            static_cast<const std::uint8_t *>(params_.input->gpu_data_ptr()) + params_.input_byte_offset);
        auto *recv_ptr = static_cast<float *>(params_.output->gpu_data_ptr());
        if (!send_ptr || !recv_ptr)
        {
            LOG_ERROR("PeerPushAllGatherRowsFP32Stage (" << name() << "): null device storage pointer");
            return false;
        }

        const bool ok = params_.tp_ctx->peerPushAllGatherRowsFP32OnStream(
            send_ptr,
            recv_ptr,
            params_.live_rows_device,
            params_.rows,
            params_.columns,
            params_.participant_device_index,
            execution.nativeStream(),
            name());
        if (!ok)
        {
            LOG_ERROR("PeerPushAllGatherRowsFP32Stage (" << name() << "): enqueue failed");
            return false;
        }
        execution.publish(params_.output);
        PerfStatsCollector::addCounter(
            "qfn_sp_hc",
            "peer_push_allgather_rows_fp32_launched",
            1.0,
            "graph_capture",
            device().toString(),
            {{"cols", std::to_string(params_.columns)}});
        return true;
    }

    StageDumpInfo PeerPushAllGatherRowsFP32Stage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;
        info.addOutput("output", params_.output, params_.rows, params_.columns);
        info.addScalarInt("rows", static_cast<std::int64_t>(params_.rows));
        info.addScalarInt("columns", static_cast<std::int64_t>(params_.columns));
        info.addScalarInt("input_byte_offset", static_cast<std::int64_t>(params_.input_byte_offset));
        return info;
    }

    std::uint64_t PeerPushAllGatherRowsFP32Stage::graphCaptureVariantSignature() const
    {
        std::uint64_t h = kFNV1a64OffsetBasis ^ 0x50504147524f5753ull;
        auto mix = [&](std::uint64_t v) { h = (h ^ v) * kFNV1a64Prime; };
        mix(static_cast<std::uint64_t>(params_.participant_device_index));
        mix(static_cast<std::uint64_t>(params_.tp_ctx ? params_.tp_ctx->degree() : 0));
        mix(reinterpret_cast<std::uintptr_t>(params_.input));
        mix(static_cast<std::uint64_t>(params_.input_byte_offset));
        mix(reinterpret_cast<std::uintptr_t>(params_.output));
        mix(static_cast<std::uint64_t>(params_.rows));
        mix(static_cast<std::uint64_t>(params_.columns));
        mix(reinterpret_cast<std::uintptr_t>(params_.live_rows_device));
        return h ? h : 1u;
    }

    // =========================================================================
    // PeerPushBroadcastLastRowFP32Stage
    // =========================================================================

    PeerPushBroadcastLastRowFP32Stage::PeerPushBroadcastLastRowFP32Stage(Params params)
        : IComputeStage(params.device_id), params_(std::move(params))
    {
        if (!params_.device_id.is_gpu() || !params_.tp_ctx || params_.tp_ctx->degree() < 2 ||
            params_.participant_device_index < 0 || params_.participant_device_index >= params_.tp_ctx->degree() ||
            params_.rows == 0u || params_.trunk_cols == 0u)
        {
            throw std::invalid_argument("PeerPushBroadcastLastRowFP32Stage requires valid GPU LocalTP context and geometry");
        }
        const std::size_t local_cap = static_cast<std::size_t>(
            qwen4ExpSPLocalRowCapacity(static_cast<int>(params_.rows), params_.tp_ctx->degree()));
        requireFP32TensorBytes(
            params_.trunk_shard, 0u, local_cap * params_.trunk_cols * sizeof(float),
            "PeerPushBroadcastLastRowFP32Stage", "trunk_shard");
        requireFP32TensorBytes(
            params_.trunk_row0, 0u, params_.trunk_cols * sizeof(float),
            "PeerPushBroadcastLastRowFP32Stage", "trunk_row0");
        if (params_.gate_cols > 0u)
        {
            requireFP32TensorBytes(
                params_.gates_shard, 0u, local_cap * params_.gate_cols * sizeof(float),
                "PeerPushBroadcastLastRowFP32Stage", "gates_shard");
            requireFP32TensorBytes(
                params_.gates_row0, 0u, params_.gate_cols * sizeof(float),
                "PeerPushBroadcastLastRowFP32Stage", "gates_row0");
        }
    }

    bool PeerPushBroadcastLastRowFP32Stage::supportsBackend(ComputeBackendType backend) const
    {
        return supportsGPUComputeBackend(backend);
    }

    bool PeerPushBroadcastLastRowFP32Stage::isGraphCapturable() const
    {
        return params_.device_id.is_gpu() &&
               params_.tp_ctx != nullptr &&
               params_.tp_ctx->degree() >= 2 &&
               params_.tp_ctx->supportsPeerPushRowShardedOnStream() &&
               params_.trunk_shard != nullptr &&
               params_.trunk_row0 != nullptr &&
               params_.rows > 0u &&
               params_.trunk_cols > 0u &&
               (params_.gate_cols == 0u || (params_.gates_shard != nullptr && params_.gates_row0 != nullptr)) &&
               params_.participant_device_index >= 0 &&
               params_.participant_device_index < params_.tp_ctx->degree();
    }

    StageBufferRequirements PeerPushBroadcastLastRowFP32Stage::getBufferRequirements() const
    {
        StageBufferRequirements req;
        req.addInput("trunk_shard", params_.trunk_shard->shape(), BufferTensorType::FP32);
        req.addInout("trunk_row0", params_.trunk_row0->shape(), BufferTensorType::FP32);
        if (params_.gate_cols > 0u)
        {
            if (params_.gates_shard == params_.gates_row0)
            {
                req.addInout("gates", params_.gates_row0->shape(), BufferTensorType::FP32);
            }
            else
            {
                req.addInput("gates_shard", params_.gates_shard->shape(), BufferTensorType::FP32);
                req.addOutput("gates_row0", params_.gates_row0->shape(), BufferTensorType::FP32);
            }
        }
        return req;
    }

    StageBufferContract PeerPushBroadcastLastRowFP32Stage::bufferContract() const
    {
        StageBufferContract contract;
        if (params_.trunk_shard_buffer_id)
            contract.addInput(*params_.trunk_shard_buffer_id);
        if (params_.trunk_row0_buffer_id)
            contract.addPreallocatedInOut(*params_.trunk_row0_buffer_id);
        if (params_.gate_cols > 0u)
        {
            if (params_.gates_shard_buffer_id && params_.gates_row0_buffer_id &&
                *params_.gates_shard_buffer_id == *params_.gates_row0_buffer_id)
            {
                contract.addPreallocatedInOut(*params_.gates_row0_buffer_id);
            }
            else
            {
                if (params_.gates_shard_buffer_id)
                    contract.addInput(*params_.gates_shard_buffer_id);
                if (params_.gates_row0_buffer_id)
                    contract.addOutput(*params_.gates_row0_buffer_id);
            }
        }
        return contract;
    }

    bool PeerPushBroadcastLastRowFP32Stage::execute(IDeviceContext *ctx)
    {
        if (!ctx || ctx->deviceId() != device())
            throw std::logic_error("PeerPushBroadcastLastRowFP32Stage device context mismatch");
        const auto execution = gpuExecution();
        execution.requirePreparedInput(params_.trunk_shard);
        execution.requirePreparedOutput(params_.trunk_row0);
        if (params_.gate_cols > 0u)
        {
            execution.requirePreparedInput(params_.gates_shard);
            execution.requirePreparedOutput(params_.gates_row0);
        }

        const auto *trunk_in = static_cast<const float *>(params_.trunk_shard->gpu_data_ptr());
        auto *trunk_out = static_cast<float *>(params_.trunk_row0->gpu_data_ptr());
        const auto *gates_in =
            (params_.gate_cols > 0u) ? static_cast<const float *>(params_.gates_shard->gpu_data_ptr()) : nullptr;
        auto *gates_out =
            (params_.gate_cols > 0u) ? static_cast<float *>(params_.gates_row0->gpu_data_ptr()) : nullptr;
        if (!trunk_in || !trunk_out || (params_.gate_cols > 0u && (!gates_in || !gates_out)))
        {
            LOG_ERROR("PeerPushBroadcastLastRowFP32Stage (" << name() << "): null device storage pointer");
            return false;
        }

        const bool ok = params_.tp_ctx->peerPushBroadcastLastRowFP32OnStream(
            trunk_in,
            trunk_out,
            params_.trunk_cols,
            gates_in,
            gates_out,
            params_.gate_cols,
            params_.live_rows_device,
            params_.rows,
            params_.participant_device_index,
            execution.nativeStream(),
            name());
        if (!ok)
        {
            LOG_ERROR("PeerPushBroadcastLastRowFP32Stage (" << name() << "): enqueue failed");
            return false;
        }
        execution.publish(params_.trunk_row0);
        if (params_.gate_cols > 0u && params_.gates_row0)
            execution.publish(params_.gates_row0);
        PerfStatsCollector::addCounter(
            "qfn_sp_hc",
            "peer_push_broadcast_last_row_fp32_launched",
            1.0,
            "graph_capture",
            device().toString());
        return true;
    }

    StageDumpInfo PeerPushBroadcastLastRowFP32Stage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;
        info.addOutput("trunk_row0", params_.trunk_row0, 1u, params_.trunk_cols);
        info.addScalarInt("rows", static_cast<std::int64_t>(params_.rows));
        info.addScalarInt("trunk_cols", static_cast<std::int64_t>(params_.trunk_cols));
        info.addScalarInt("gate_cols", static_cast<std::int64_t>(params_.gate_cols));
        return info;
    }

    std::uint64_t PeerPushBroadcastLastRowFP32Stage::graphCaptureVariantSignature() const
    {
        std::uint64_t h = kFNV1a64OffsetBasis ^ 0x505042434c524f57ull;
        auto mix = [&](std::uint64_t v) { h = (h ^ v) * kFNV1a64Prime; };
        mix(static_cast<std::uint64_t>(params_.participant_device_index));
        mix(static_cast<std::uint64_t>(params_.tp_ctx ? params_.tp_ctx->degree() : 0));
        mix(reinterpret_cast<std::uintptr_t>(params_.trunk_shard));
        mix(reinterpret_cast<std::uintptr_t>(params_.trunk_row0));
        mix(static_cast<std::uint64_t>(params_.trunk_cols));
        mix(reinterpret_cast<std::uintptr_t>(params_.gates_shard));
        mix(reinterpret_cast<std::uintptr_t>(params_.gates_row0));
        mix(static_cast<std::uint64_t>(params_.gate_cols));
        mix(static_cast<std::uint64_t>(params_.rows));
        mix(reinterpret_cast<std::uintptr_t>(params_.live_rows_device));
        return h ? h : 1u;
    }
} // namespace llaminar2
