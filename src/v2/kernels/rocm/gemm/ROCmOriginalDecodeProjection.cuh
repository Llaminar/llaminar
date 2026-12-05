/**
 * @file ROCmOriginalDecodeProjection.cuh
 * @brief Participant-local native M1 projection admission and execution tiles (HIP).
 *
 * Uses the original prepared source's canonical measured ROCm M1 schedule
 * (rocmGemv_native_quantised_query_serial_m1_config_with_policy) and the
 * common K32/floating arithmetic. A single resident ROCm grid can run several
 * such projections without a second weight representation or GEMM child
 * launch; the canonical decoder authority is threaded from the enclosing
 * kernel's immutable prepared-engine table view.
 */
#pragma once

#include "ROCmOriginalDecodeProjection.h"
#include "ROCmOriginalFloatingProjectionTile.cuh"
#include "ROCmRetainedKpartProjection.cuh"
#include "backends/DeviceId.h"
#include "backends/rocm/ROCmHardwareMetadata.h"

#include <hip/hip_runtime.h>
#include <stdexcept>

/*
 * ROCm serial-M1 geometry query provided by the native-quantised GEMV
 * translation unit; the same canonical measured tables the ordinary ROCm
 * dispatch uses (no runtime rules are duplicated here).
 */
extern "C" bool rocmGemv_native_quantised_query_serial_m1_config_with_policy(
    uint8_t arithmetic_policy_codebook_id, int N, int K, int *kb, int *target_waves_per_cu);

namespace llaminar2::rocm::retained_projection
{
    /** @brief Non-overlapping numerical families, selected once from the original prepared encoding. */
    enum class DecodeKind : std::uint8_t { Q8, Native, F32, F16, BF16 };

    /** @brief Original device-readable row projection and K partition schedule. */
    struct DecodeProjection
    {
        DeviceNativeQuantisedMatrixDesc native;
        const void *floatingWeights = nullptr;
        float *output = nullptr;
        int columns = 0;
        int reduction = 0;
        unsigned partitions = 0;
        unsigned blocksPerPartition = 0;
        unsigned tiles = 0;
        DecodeKind kind = DecodeKind::F32;

        /** @return Whole native K32 packing is required only by native quantized paths. */
        [[nodiscard]] __host__ __device__ bool packed() const noexcept
        { return kind == DecodeKind::Q8 || kind == DecodeKind::Native; }
    };

    /**
     * @brief Seal live columns and the original arithmetic schedule before capture.
     * @param device Exact ROCm participant used by the normal projection policy.
     * @param weights One original native-density weight view, already admitted and prepared.
     * @param columns Positive live output width.
     * @param reduction Original exact physical row width.
     * @param output Stable FP32 destination, with no epilogue included.
     * @return Backend-owned device argument for the same arithmetic the ordinary ROCm M1 dispatch uses.
     */
    inline DecodeProjection prepareDecodeProjection(DeviceId device, const DecodeProjectionWeights &weights,
        int columns, int reduction, float *output)
    {
        if (!device.is_rocm() || columns <= 0 || reduction <= 0 || !output)
            throw std::invalid_argument("Resident ROCm projection requires positive geometry and owned output");
        DecodeProjection d{.output = output, .columns = columns, .reduction = reduction};
        if (const auto *const p = std::get_if<NativeDecodeProjection>(&weights))
        {
            const auto &w = p->weights;
            int kb = 0;
            if (!w.valid() || w.n != columns || w.k != reduction || reduction % 32 || !w.source_identity_present ||
                w.blocks_per_row != static_cast<unsigned>(reduction / 32) ||
                !rocmGemv_native_quantised_query_serial_m1_config_with_policy(
                    w.arithmeticPolicyCodebookId(), w.n, w.k, &kb, nullptr) ||
                kb <= 0 || static_cast<unsigned>(kb) > w.blocks_per_row)
                throw std::invalid_argument("Resident ROCm projection has no original native M1 schedule");
            d.native = w;
            d.partitions = static_cast<unsigned>(kb);
            d.blocksPerPartition = 1u + (w.blocks_per_row - 1u) / d.partitions;
            d.tiles = 1u + (static_cast<unsigned>(columns) - 1u) / 32u;
            d.kind = w.codebook_id == 19u && !w.mins && !w.emins && !w.metadata_layout ? DecodeKind::Q8 : DecodeKind::Native;
        }
        else
        {
            const auto &w = std::get<FloatingDecodeProjection>(weights);
            if (!w.weights || w.reduction != reduction || w.columns != columns)
                throw std::invalid_argument("Resident ROCm projection lost its prepared floating weight view");
            d.floatingWeights = w.weights;
            d.tiles = static_cast<unsigned>(columns);
            switch (w.encoding)
            {
                case FloatingDecodeProjection::Encoding::FP32: d.kind = DecodeKind::F32; break;
                case FloatingDecodeProjection::Encoding::FP16: d.kind = DecodeKind::F16; break;
                case FloatingDecodeProjection::Encoding::BF16: d.kind = DecodeKind::BF16; break;
                default: throw std::invalid_argument("Resident ROCm projection has invalid floating encoding");
            }
        }
        return d;
    }

    /** @brief One CTA role at a time borrows the same physical shared tile. */
    union DecodeProjectionScratch
    {
        float native[kPartitionChunk][32];
        float floating[floating_projection::kOriginalBlockThreads];
    };

    /** @brief Evaluate the fixed-order floating tile using the standalone column tree. */
    template<floating_projection::NativeWeight Encoding>
    __device__ __forceinline__ float floatingDecodeColumn(const DecodeProjection &d, const float *row, unsigned col,
        float (&scratch)[floating_projection::kOriginalBlockThreads])
    {
        const auto base = static_cast<std::size_t>(col) * d.reduction;
        return floating_projection::originalBlockDot(d.reduction,
            [&](int k) { return row[k]; },
            [&](int k) { return floating_projection::readWeight<Encoding>(d.floatingWeights, base + k); }, scratch);
    }

    /** @brief Original 256-thread ROCm tile and FP32 publication for a witnessed live work item. */
    template<bool GeneralNative>
    __device__ __forceinline__ void publishDecodeTile(const DecodeProjection &d, const float *row,
        const std::int8_t *codes, const float *scales, unsigned tile, DecodeProjectionScratch &scratch,
        ::llaminar2::rocm_q8_residual::NativeDecoder decoder)
    {
        if (d.packed())
        {
            const unsigned start = tile * 32u;
            const unsigned col = start + (threadIdx.x & 31u);
            const auto value = foldTile32<GeneralNative>(d.native, d.partitions, d.blocksPerPartition, start,
                codes, scales, scratch.native, decoder);
            if (threadIdx.x < 32u && col < static_cast<unsigned>(d.columns)) d.output[col] = value;
            return;
        }
        using W = floating_projection::NativeWeight;
        float value;
        switch (d.kind)
        {
            case DecodeKind::F32: value = floatingDecodeColumn<W::FP32>(d, row, tile, scratch.floating); break;
            case DecodeKind::F16: value = floatingDecodeColumn<W::FP16>(d, row, tile, scratch.floating); break;
            case DecodeKind::BF16: value = floatingDecodeColumn<W::BF16>(d, row, tile, scratch.floating); break;
            default: __builtin_trap(); return;
        }
        if (threadIdx.x == 0u) d.output[tile] = value;
        // Warp zero may be reading partials until the final store. Do not
        // allow a later CTA task to recycle that shared bank too early.
        __syncthreads();
    }
} // namespace llaminar2::rocm::retained_projection
