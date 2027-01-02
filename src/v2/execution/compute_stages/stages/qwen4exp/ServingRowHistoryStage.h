/**
 * @file ServingRowHistoryStage.h
 * @brief A short history of rows of one request that a verifier must not advance yet.
 *
 * Some state of a request is just its last few rows: the raw index keys of an
 * incomplete pool, or the inputs that the next n-grams and convolutions need.
 * A verifier computes rows that may be rejected. This stage keeps the rows of
 * the verifier; when it settles, the accepted ones enter the history.
 */
#pragma once

#include "../../IComputeStage.h"
#include "../../StageParamsBase.h"

#include <cstddef>

namespace llaminar2
{
class PooledKVBlockForward;

class ServingRowHistoryStage final : public IComputeStage
{
public:
    struct Params
    {
        STAGE_PARAMS_COMMON_FIELDS;
        const PooledKVBlockForward *seat = nullptr; ///< Its position precedes the first row.
        const void *source = nullptr; ///< Rows of the verifier, in order.
        void *kept = nullptr;         ///< Where they stay until the verifier settles.
        void *history = nullptr;      ///< State of the request.
        std::size_t row_bytes = 0;
        int rows = 0;                 ///< Rows of the verifier that belong to this request.
        int request = 0;              ///< Place of the request in the verifier.
        int history_rows = 0;
        bool groups = false; ///< The history has the rows since the last multiple of history_rows, else always the last ones.
    };

    /** @throws std::invalid_argument For missing or empty extents. */
    explicit ServingRowHistoryStage(Params params);
    bool execute(IDeviceContext *ctx) override;
    ComputeStageType type() const override { return ComputeStageType::MODEL_STATE_UPDATE; }
    const char *stageTypeName() const override { return "QWEN4EXP_PLE_RETAIN_CANDIDATES"; }
    bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::CPU; }
    std::string name() const override { return "ServingRowHistory"; }
    StageDumpInfo buildDumpInfoImpl() const override;

    bool hasVerifierStateCapture() const override { return true; }
    bool requiresVerifierStateCaptureForPublication() const override { return true; }
    CPUVerifierStateRestorePlan planCPUVerifierStateRestoreRow(int row) override;
    bool planCPUVerifierStateRestoreRows(const int *rows, int requests, std::vector<CPUVerifierStateRestorePlan> &plans) override;
    bool restoreVerifierStateCaptureRow(int row, void *stream = nullptr) override;
    bool restoreVerifierStateCaptureRows(const int *rows, int requests, void *stream) override;

private:
    Params params_;
    CPUVerifierStateRestoreDestination destination_;
    int position_ = -1; ///< Tokens before the rows that are kept; negative while there are none.
};
} // namespace llaminar2
