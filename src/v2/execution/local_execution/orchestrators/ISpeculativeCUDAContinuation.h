/**
 * @file ISpeculativeCUDAContinuation.h
 * @brief One DeepSeek-V4 speculative request on one CUDA device or one tensor-parallel domain.
 */
#pragma once

#include "execution/config/DecodeStepBudget.h"

namespace llaminar2::deepseek4
{
struct DSparkCUDAGenerationRequest;
struct DSparkCUDAWindowResult;
class DeepSeekV4DSparkCUDAColdRequirements;
} // namespace llaminar2::deepseek4

namespace llaminar2
{
/**
 * @brief The request lifecycle that the runner drives, independent of the device count.
 * @details Every member of a tensor-parallel domain holds the whole drafter, all target
 * banks and the same decisions. The domain reports one result, and members that disagree
 * are a fatal error.
 */
class ISpeculativeCUDAContinuation
{
public:
    virtual ~ISpeculativeCUDAContinuation() = default;
    /** @return Whether every member captured its program over the sealed serving workspace. */
    [[nodiscard]] virtual bool hasPreparedDSparkCUDAProgram() const noexcept = 0;
    /** @return Whether a request is admitted. */
    [[nodiscard]] virtual bool hasAdmittedDSparkCUDARequest() const noexcept = 0;
    /**
     * @return Committed tokens of the current request. The prefill publishes them first, then the terminal observation of
     * each window; between windows no device work can move them.
     */
    [[nodiscard]] virtual int committedDSparkCUDAFrontier() const = 0;
    /** @brief Bind the current request after its prefill has retired. */
    virtual void admitDSparkCUDARequest(deepseek4::DSparkCUDAGenerationRequest request) = 0;
    /** @brief Run one bounded publication window. @return Tokens valid until the next window or reset. */
    [[nodiscard]] virtual deepseek4::DSparkCUDAWindowResult decodeDSparkCUDAWindow(DecodeStepBudget budget) = 0;
};
} // namespace llaminar2
