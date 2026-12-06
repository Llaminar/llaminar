/**
 * @file CUDARetainedPrefillCommon.h
 * @brief Pure-C++ host/device ABI shared by persistent cooperative CUDA Prefill megakernels.
 */
#pragma once

#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"

#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::retained_prefill
{
    /** @brief Weight encoding accepted by persistent CUDA prefill megakernels. */
    enum class WeightEncoding : std::uint8_t
    {
        Absent = 0,
        NativeQuantised = 1,
        FP16 = 2,
        BF16 = 3,
        FP32 = 4,
    };

    /** @brief Immutable prepared weight matrix operand borrowed for one prefill phase. */
    struct PrefillMatrixOperand
    {
        WeightEncoding encoding = WeightEncoding::Absent;
        DeviceNativeQuantisedMatrixDesc quantised{};
        const void *floating_weights = nullptr;
        int n = 0;
        int k = 0;
    };

    /** @brief Round byte extent up to a 64-byte boundary. */
    [[nodiscard]] constexpr std::size_t alignUp64(std::size_t v) noexcept
    {
        return (v + 63u) & ~std::size_t{63u};
    }
} // namespace llaminar2::cuda::retained_prefill
