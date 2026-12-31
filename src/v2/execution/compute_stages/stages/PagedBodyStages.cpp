/**
 * @file PagedBodyStages.cpp
 * @brief Check the operands of a layer and record its launches.
 */
#include "PagedBodyStages.h"

#include "kernels/common/PagedBodyRecorder.h"
#include "utils/Logger.h"

#include <string_view>
#include <utility>

namespace llaminar2
{
namespace
{
/** @return Whether @p tensor is FP32 and holds the rows of the body. Projection buffers may have room for more. */
bool holds(const ITensor *tensor, std::size_t values)
{
    return tensor && std::string_view(tensor->dtype_name()) == "FP32" && tensor->numel() >= values;
}
/** @return The heads of the layer, or null if the stage is not bound to one. */
const paged_attention::Heads *headsOf(const IPagedBodyRecorder *body, int layer)
{
    if (!body || layer < 0 || static_cast<std::size_t>(layer) >= body->binding().layers.size()) return nullptr;
    return &body->binding().layers[layer].heads;
}
bool isGPU(ComputeBackendType backend)
{
    return backend == ComputeBackendType::GPU_CUDA || backend == ComputeBackendType::GPU_ROCM;
}
bool report(const char *stage, int layer, const std::string &reason)
{
    if (reason.empty()) return true;
    LOG_ERROR("[" << stage << "] layer " << layer << ": " << reason);
    return false;
}
} // namespace

PagedBodyAppendStage::PagedBodyAppendStage(Params params) : IComputeStage(params.device_id), params_(std::move(params)) {}
bool PagedBodyAppendStage::supportsBackend(ComputeBackendType backend) const { return isGPU(backend); }

bool PagedBodyAppendStage::execute(IDeviceContext *)
{
    const auto *heads = headsOf(params_.body, params_.layer);
    if (!params_.device_id.is_gpu() || !heads) return report("PagedBodyAppend", params_.layer, "not bound to a layer of a GPU serving body");
    const std::size_t values = static_cast<std::size_t>(params_.body->binding().rows) * heads->keys * heads->width;
    if (!holds(params_.K, values) || !holds(params_.V, values)) return report("PagedBodyAppend", params_.layer, "K and V must be FP32 rows of the body");
    return report("PagedBodyAppend", params_.layer, params_.body->append(params_.layer, static_cast<const float *>(params_.K->gpu_data_ptr()),
        static_cast<const float *>(params_.V->gpu_data_ptr()), gpuStream()));
}
StageBufferContract PagedBodyAppendStage::bufferContract() const
{
    if (!params_.k_buffer_id || !params_.v_buffer_id) return {};
    return StageBufferContract::build().addInput(*params_.k_buffer_id).addInput(*params_.v_buffer_id);
}
StageDumpInfo PagedBodyAppendStage::buildDumpInfoImpl() const
{
    StageDumpInfo info;
    if (params_.K) info.addInput("K", params_.K, params_.K->rows(), params_.K->cols());
    if (params_.V) info.addInput("V", params_.V, params_.V->rows(), params_.V->cols());
    info.addScalarInt("layer", params_.layer);
    return info;
}

PagedBodyAttentionStage::PagedBodyAttentionStage(Params params) : IComputeStage(params.device_id), params_(std::move(params)) {}
bool PagedBodyAttentionStage::supportsBackend(ComputeBackendType backend) const { return isGPU(backend); }

bool PagedBodyAttentionStage::execute(IDeviceContext *)
{
    const auto *heads = headsOf(params_.body, params_.layer);
    if (!params_.device_id.is_gpu() || !heads) return report("PagedBodyAttention", params_.layer, "not bound to a layer of a GPU serving body");
    const std::size_t values = static_cast<std::size_t>(params_.body->binding().rows) * heads->queries * heads->width;
    if (!holds(params_.Q, values) || !holds(params_.output, values))
        return report("PagedBodyAttention", params_.layer, "Q and the output must be FP32 rows of the body");
    return report("PagedBodyAttention", params_.layer, params_.body->attend(params_.layer, static_cast<const float *>(params_.Q->gpu_data_ptr()),
        static_cast<float *>(params_.output->gpu_data_ptr()), gpuStream()));
}
StageBufferContract PagedBodyAttentionStage::bufferContract() const
{
    if (!params_.q_buffer_id || !params_.output_buffer_id) return {};
    return StageBufferContract::build().addInput(*params_.q_buffer_id).addOutput(*params_.output_buffer_id);
}
StageDumpInfo PagedBodyAttentionStage::buildDumpInfoImpl() const
{
    StageDumpInfo info;
    if (params_.Q) info.addInput("Q", params_.Q, params_.Q->rows(), params_.Q->cols());
    if (params_.output) info.addOutput("output", params_.output, params_.output->rows(), params_.output->cols());
    info.addScalarInt("layer", params_.layer);
    return info;
}
} // namespace llaminar2
