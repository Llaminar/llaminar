/**
 * @file PooledKVAppendStage.cpp
 * @brief Map exact native CPU projection rows into the already admitted packed suffix.
 */
#include "PooledKVAppendStage.h"
#include "PooledKVBlockForward.h"
#include "utils/Logger.h"
#include <algorithm>
#include <string_view>

namespace llaminar2
{
PooledKVAppendStage::PooledKVAppendStage(Params params)
    : IComputeStage(params.device_id), params_(std::move(params))
{
}

bool PooledKVAppendStage::execute(IDeviceContext *)
{
    auto *owner = params_.forward;
    const auto *k = params_.K;
    const auto *v = params_.V;
    if (!params_.device_id.is_cpu() || !owner || !k || !v ||
        std::string_view(k->dtype_name()) != "FP32" || std::string_view(v->dtype_name()) != "FP32" ||
        params_.layer_idx < 0 || static_cast<std::size_t>(params_.layer_idx) >= owner->pageLayout().sections.size() ||
        params_.row_offset < 0 || params_.live_rows <= 0)
    {
        LOG_ERROR("[PooledKVAppendStage] Expected original CPU block owner and exact FP32 projection");
        return false;
    }
    const auto width = static_cast<std::size_t>(owner->kvHeads()) * owner->headDim();
    const auto rows = static_cast<std::size_t>(params_.live_rows);
    const auto first = static_cast<std::size_t>(params_.row_offset);
    const auto *keys = k->fp32_data();
    const auto *values = v->fp32_data();
    // Projection buffers can retain capacity for more rows. Divide by native
    // width before multiplying so malformed extents never overflow or alias.
    const auto extent = std::min(k->numel(), v->numel()) / width;
    if (!keys || !values || first > extent || rows > extent - first)
    {
        LOG_ERROR("[PooledKVAppendStage] Live row interval exceeds the original FP32 projection storage");
        return false;
    }
    const PhysicalPagePool::FrameSection section{static_cast<std::size_t>(params_.layer_idx)};
    owner->writeLayer(section, {keys + first * width, rows * width}, {values + first * width, rows * width},
        params_.kv_rotation, params_.turboquant_ctx);
    // Without an attention reader the written layer is complete as is.
    if (params_.completes_layer && !owner->consumeLayer(section, [](const CPUNativePagedKVView &) { return true; }))
    {
        LOG_ERROR("[PooledKVAppendStage] KV-only pooled layer could not complete");
        return false;
    }
    return true;
}

StageDumpInfo PooledKVAppendStage::buildDumpInfoImpl() const
{
    StageDumpInfo info;
    if (params_.K)
        info.addInput("K", params_.K, params_.K->rows(), params_.K->cols());
    if (params_.V)
        info.addInput("V", params_.V, params_.V->rows(), params_.V->cols());
    info.addScalarInt("layer_idx", params_.layer_idx);
    info.addScalarInt("row_offset", params_.row_offset);
    info.addScalarInt("live_rows", params_.live_rows);
    return info;
}
} // namespace llaminar2
