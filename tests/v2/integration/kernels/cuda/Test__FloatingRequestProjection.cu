/** @file Test__FloatingRequestProjection.cu
 * @brief Native captured floating request-row projection regression.
 */
#include "../qwen4exp/FloatingRequestProjectionTest.h"
#include "backends/cuda/CUDAHardwareMetadata.h"

namespace
{
/** @brief The CUDA backend admits the hardware metadata in the product. These tests launch projections without a backend, and projections choose their grid from it. */
struct HardwareAdmission final : ::testing::Environment
{
    void SetUp() override { llaminar2::initializeCUDAHardwareMetadata(); }
};
[[maybe_unused]] const auto *const hardwareAdmission = ::testing::AddGlobalTestEnvironment(new HardwareAdmission);
} // namespace
