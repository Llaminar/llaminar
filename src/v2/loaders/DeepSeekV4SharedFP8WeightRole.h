#pragma once
/** @file DeepSeekV4SharedFP8WeightRole.h
 * @brief Translate frozen weight identity into the admitted Hopper triplet's logical roles.
 */
#include "WeightIdentity.h"
#include "config/DeepSeekV4RoutedPrefillArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4SharedArithmetic.h"
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
#include "backends/cuda/CUDAHardwareMetadata.h"
#endif
#include "kernels/deepseek4/DeepSeekV4SharedFP8Geometry.h"
#include <optional>
#include <stdexcept>
#include <string_view>
#include "models/ModelCapabilities.h"

namespace llaminar2::deepseek4 {
/** @brief The physical weight encoding follows the original capacity decision,
 * not a second choice based solely on the GPU that happens to load the tensor. */
[[nodiscard]] inline SharedArithmetic resolveSharedArithmetic(DeviceId device, std::string_view architecture,
    CountedRoutedArithmetic family)
{
    if (family == CountedRoutedArithmetic::ExactQ8) return SharedArithmetic::Original;
    if (family != CountedRoutedArithmetic::GroupedBF16 || !device.is_cuda() || architecture != kDeepSeekV4Architecture)
        throw std::invalid_argument("DeepSeek-V4 grouped weight policy lost its admitted CUDA cohort");
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    if (hardware.sm_major == 9 && hardware.sm_minor == 0)
        return SharedArithmetic::HopperFP8K128V2;
#endif
    throw std::invalid_argument("DeepSeek-V4 shared FP8 requires an SM90a participant and linked Hopper support");
}

/** @brief Shared by the loader and BOM compiler, after model admission. */
[[nodiscard]] inline constexpr std::optional<SharedFP8Geometry::Matrix> sharedFP8MatrixRole(WeightRole role) noexcept
{
    using Matrix = SharedFP8Geometry::Matrix;
    switch (role) {
        case WeightRole::SharedExpertGate: return Matrix::Gate;
        case WeightRole::SharedExpertUp: return Matrix::Up;
        case WeightRole::SharedExpertDown: return Matrix::Down;
        default: return std::nullopt;
    }
}

/** @brief Check the selected TP-local projection geometry before pricing or packing it. */
[[nodiscard]] inline constexpr bool sharedFP8MatrixShape(SharedFP8Geometry::Matrix matrix,
    unsigned output, unsigned reduction) noexcept
{
    using G = SharedFP8Geometry;
    switch (matrix) {
        case G::Matrix::Gate:
        case G::Matrix::Up: return output == G::intermediate && reduction == G::hidden;
        case G::Matrix::Down: return output == G::hidden && reduction == G::intermediate;
    }
    return false;
}
}
