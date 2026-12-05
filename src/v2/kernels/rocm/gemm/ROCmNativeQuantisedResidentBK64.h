/**
 * @file ROCmNativeQuantisedResidentBK64.h
 * @brief Participant-local native tensor tile binding for a retained ROCm compute region.
 *
 * Each tile uses the original prepared bytes and public K ordering. A region
 * owns allocation lifetime, row authority, and publication between waves;
 * neither a tile nor its device dispatch can submit another kernel.
 */
#pragma once

#include "backends/DeviceId.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/common/DeviceRowRange.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/common/NativeQuantisedGroupedDecodePolicy.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedPrefillSchedule.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

extern "C" bool rocmGemv_native_quantised_query_serial_m1_config_with_policy(
    uint8_t arithmetic_policy_codebook_id, int N, int K, int *kb, int *target_waves_per_cu);

namespace llaminar2::rocm::prefill
{
    using CanonicalM1PartitionGeometry = ::llaminar2::cuda::prefill::CanonicalM1PartitionGeometry;

    /** @brief Cold-proven dense tile domain, selected from all original prepared projections. */
    enum class ResidentBK64TileDomain : std::uint8_t { AllCodebooks, Q8Only };
    inline constexpr std::uint8_t kResidentBK64Q8_0 = 19; ///< Exact Q8_0 execution codebook.

    /** @return Whether this original bound payload admits the direct 16-byte Q8 tensor copy. */
    [[nodiscard]] inline __host__ __device__ bool canUseResidentQ8Tile(
        const DeviceNativeQuantisedMatrixDesc &w) noexcept
    {
        return w.codebook_id == kResidentBK64Q8_0 && w.payload &&
            reinterpret_cast<std::uintptr_t>(w.payload) % 16u == 0u;
    }

    /** @brief This homogeneous CTA width lets quantized and other compute tiles share one resident grid. */
    struct ResidentBK64Geometry
    {
        static constexpr unsigned rows = 16u;
        static constexpr unsigned columns = 64u;
        static constexpr unsigned warpsM = 1u;
        static constexpr unsigned warpsN = 8u;
        static constexpr unsigned threads = warpsM * warpsN * 32u;
        static constexpr unsigned stages = 1u;
        static constexpr std::size_t scratchBytes = 8192u;
    };

    /** @brief Device ABI for one admitted original matrix in a resident wave. */
    struct ResidentBK64Projection
    {
        DeviceNativeQuantisedMatrixDesc weights;
        float *output;                              ///< Existing participant-local FP32 tile destination.
        CanonicalM1PartitionGeometry serial;         ///< Original policy codebook's ascending K partition order.
        int orderedReducer;                         ///< The public native path applies its ordered reducer when nonzero.
        std::uint8_t shard;                          ///< Physical template owner from the existing ROCm catalog.
        ::llaminar2::NativeEmbeddingIQTables tables;
    };

    /**
     * @brief Host-side admission using the same measured serial-M1 tables the ordinary ROCm dispatch uses.
     */
    inline ResidentBK64Projection prepareResidentBK64Projection(DeviceId device,
        DeviceNativeQuantisedMatrixDesc weight, float *destination, ::llaminar2::NativeEmbeddingIQTables tables)
    {
        if (!device.is_rocm() || !destination || !weight.valid() || !weight.source_identity_present ||
            weight.k <= 0 || (weight.k % 32) != 0)
            throw std::invalid_argument("ROCm resident BK64 projection requires an admitted native matrix and output");
        int kb = 0;
        if (!rocmGemv_native_quantised_query_serial_m1_config_with_policy(
                weight.arithmeticPolicyCodebookId(), weight.n, weight.k, &kb, nullptr) ||
            kb <= 0 || static_cast<unsigned>(kb) > weight.blocks_per_row)
            throw std::invalid_argument("ROCm resident BK64 projection has no original measured M1 partition schedule");
        return {weight, destination,
            {kb, (static_cast<int>(weight.blocks_per_row) + kb - 1) / kb}, 0,
            weight.codebook_id, tables};
    }
}
