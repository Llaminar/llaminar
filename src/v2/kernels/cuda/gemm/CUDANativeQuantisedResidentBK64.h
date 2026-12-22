/**
 * @file CUDANativeQuantisedResidentBK64.h
 * @brief Participant-local native tensor tile binding for a retained CUDA compute region.
 *
 * Each tile uses the original prepared bytes and public K ordering. A region
 * owns allocation lifetime, row authority, and publication between waves;
 * neither a tile nor its device dispatch can submit another kernel.
 */
#pragma once

#include "CUDANativeQuantisedPrefillSchedule.h"
#include "backends/DeviceId.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/common/DeviceRowRange.h"
#include "kernels/common/NativeCooperativeKernel.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace llaminar2::cuda::prefill
{
    /** @brief This homogeneous CTA width lets quantized and other compute tiles share one resident grid. */
    struct ResidentBK64Geometry
    {
        static constexpr unsigned rows = 16u;
        static constexpr unsigned columns = 64u;
        static constexpr unsigned warpsM = 1u;
        static constexpr unsigned warpsN = 8u;
        static constexpr unsigned threads = warpsM * warpsN * 32u;
        static constexpr unsigned stages = 1u;
        /** Covers all metadata and correction layouts, including aligned CTA scratch reuse. */
        static constexpr std::size_t scratchBytes = 8192u;
    };

    /** @brief Device ABI for one admitted original matrix in a resident wave. */
    struct ResidentBK64Projection
    {
        DeviceNativeQuantisedMatrixDesc weights;
        float *output;                              ///< Existing participant-local FP32 tile destination.
        CanonicalM1PartitionGeometry serial;         ///< Original policy codebook's ascending K partition order.
        int orderedReducer;                         ///< The public native path applies its ordered reducer when nonzero.
        std::uint8_t shard;                          ///< Physical template owner from the existing CUDA catalog.
    };

    /**
     * @brief Admit one resident quantized projection without selecting any runtime rows or owning new weight bytes.
     * @param device Exact CUDA participant with the observed original CUDA hardware metadata.
     * @param weight Existing immutable native weight view with both storage and source codebooks intact.
     * @param destination Existing exact FP32 output bank.
     * @return Sealed backend tile identity; invalid, foreign or unsupported bindings throw.
     * @details Live-row authority and its positive tile count belong to the enclosing wave.
     */
    [[nodiscard]] ResidentBK64Projection prepareResidentBK64Projection(DeviceId device,
        DeviceNativeQuantisedMatrixDesc weight, float *destination);

    /** @brief One original activation pack followed by a live, full-column NativeQuantised projection. */
    struct ResidentBK64Wave
    {
        DeviceRowRange rows;
        ResidentBK64Projection projection;
        const float *input;                   ///< Original FP32 activation rows.
        std::int8_t *codes;                    ///< Existing admitted dense K32 publication.
        float *scales;                         ///< Existing admitted original scale array.
    };

    /** @brief One reusable closed CUDA projection program with an exact stream and resident envelope. */
    class ResidentBK64WaveProgram final
    {
    public:
        /**
         * @brief Authenticate capture identity, original prepared weight, buffers and exact compiled occupancy.
         * @param device Exact CUDA participant, already admitted to the original graph.
         * @param rows The original single logical forward prefix and count lifetime.
         * @param weight Existing immutable NativeQuantised matrix.
         * @param input Existing original FP32 activation and its admitted binding.
         * @param output Existing original FP32 output and its admitted binding.
         * @param codes Existing dense K32 bank; capacity must cover all admitted rows without allocation.
         * @param scales Existing scale bank; capacity must cover all admitted rows without allocation.
         * @param generation Immutable arena workspace generation.
         * @return Cold owner; no device work or replay count is read.
         */
        [[nodiscard]] static ResidentBK64WaveProgram prepare(DeviceId device, DeviceRowRange rows,
            DeviceNativeQuantisedMatrixDesc weight, const float *input, float *output,
            std::span<std::int8_t> codes, std::span<float> scales, std::uint64_t generation);

        /** @brief Record one cooperative compute wave and, only for counted rows, its necessary controller. */
        void record(void *stream, std::uint64_t generation) const;

        /** @return This exact loaded function's maximum reusable CTAs; never an issued launch extent. */
        unsigned residentLimit() const noexcept { return resident_.maximumGrid(); }

    private:
        /** @brief Seal the exclusive participant-local operands with the original native admission. */
        ResidentBK64WaveProgram(ResidentBK64Wave wave, NativeCooperativeKernelAdmission resident)
            : wave_(wave), resident_(resident) {}
        ResidentBK64Wave wave_;
        NativeCooperativeKernelAdmission resident_;
    };
}
