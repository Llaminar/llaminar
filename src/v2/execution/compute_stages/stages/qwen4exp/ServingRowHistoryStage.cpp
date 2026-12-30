/**
 * @file ServingRowHistoryStage.cpp
 * @brief A short history of rows of one request that a verifier must not advance yet.
 */
#include "ServingRowHistoryStage.h"

#include "../PooledKVBlockForward.h"

#include <cstring>
#include <stdexcept>

namespace llaminar2
{
ServingRowHistoryStage::ServingRowHistoryStage(Params params)
    : IComputeStage(params.device_id), params_(params),
      destination_{params.history, params.row_bytes * static_cast<std::size_t>(std::max(0, params.history_rows))}
{
    const auto &p = params_;
    if (!p.device_id.is_cpu() || !p.seat || !p.source || !p.kept || !p.history || !p.row_bytes || p.rows <= 0 || p.history_rows <= 0 || p.request < 0)
        throw std::invalid_argument("The history of a serving request needs CPU rows and a seat");
}

bool ServingRowHistoryStage::execute(IDeviceContext *)
{
    std::memcpy(params_.kept, params_.source, params_.row_bytes * static_cast<std::size_t>(params_.rows));
    position_ = params_.seat->position();
    return true;
}

CPUVerifierStateRestorePlan ServingRowHistoryStage::planCPUVerifierStateRestoreRow(int row)
{
    if (row < 0) return {.status = CPUVerifierStateRestorePlanStatus::NoOp};
    row -= params_.request * params_.rows;
    if (row < 0 || row >= params_.rows || position_ < 0) return {.status = CPUVerifierStateRestorePlanStatus::Invalid};
    return {.status = CPUVerifierStateRestorePlanStatus::Ready, .kind = CPUVerifierStateRestorePlanKind::NativeAcceptedPrefixCommit,
        .native_destinations = {&destination_, 1}};
}

bool ServingRowHistoryStage::planCPUVerifierStateRestoreRows(const int *rows, int requests, std::vector<CPUVerifierStateRestorePlan> &plans)
{
    if (!rows || params_.request >= requests) return false;
    plans.push_back(planCPUVerifierStateRestoreRow(rows[params_.request]));
    return plans.back().status != CPUVerifierStateRestorePlanStatus::Invalid;
}

bool ServingRowHistoryStage::restoreVerifierStateCaptureRows(const int *rows, int requests, void *stream)
{
    if (!rows || params_.request >= requests) return false;
    return rows[params_.request] < 0 || restoreVerifierStateCaptureRow(rows[params_.request], stream);
}

bool ServingRowHistoryStage::restoreVerifierStateCaptureRow(int row, void *)
{
    row -= params_.request * params_.rows;
    if (row < 0 || row >= params_.rows || position_ < 0) return false;
    const int accepted = row + 1;
    // The old rows of the history, followed by the accepted ones, minus those that are no longer needed.
    const int old = params_.groups ? position_ % params_.history_rows : params_.history_rows;
    const int first = params_.groups ? (old + accepted) / params_.history_rows * params_.history_rows : accepted;
    auto *history = static_cast<std::byte *>(params_.history);
    const auto *kept = static_cast<const std::byte *>(params_.kept);
    for (int from = first, to = 0; from < old + accepted; ++from, ++to)
    {
        const auto *source = from < old ? history + static_cast<std::size_t>(from) * params_.row_bytes
                                        : kept + static_cast<std::size_t>(from - old) * params_.row_bytes;
        std::memmove(history + static_cast<std::size_t>(to) * params_.row_bytes, source, params_.row_bytes);
    }
    position_ = -1; // A second settlement would advance the history twice.
    return true;
}

StageDumpInfo ServingRowHistoryStage::buildDumpInfoImpl() const
{
    StageDumpInfo info;
    info.addScalarInt("rows", params_.rows);
    info.addScalarInt("history_rows", params_.history_rows);
    info.addScalarInt("row_bytes", static_cast<std::int64_t>(params_.row_bytes));
    return info;
}
} // namespace llaminar2
