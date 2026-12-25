/**
 * @file CUDAOriginalDecodeProjection.cuh
 * @brief Participant-local native M1 projection admission and execution tiles.
 *
 * Uses the original prepared source's canonical M1 schedule and the common
 * K32/floating arithmetic. A single resident CUDA grid can run several such
 * projections without a second weight representation or GEMM child launch.
 */
#pragma once

#include "CUDAOriginalDecodeProjection.h"
#include "CUDAOriginalFloatingProjectionTile.cuh"
#include "CUDARetainedKpartProjection.cuh"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedPrefillHostPolicy.h"

#include <stdexcept>

namespace llaminar2::cuda::retained_projection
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
     * @param device Exact CUDA participant used by the normal projection policy.
     * @param weights One original native-density weight view, already admitted and prepared.
     * @param columns Positive live output width.
     * @param reduction Original exact physical row width.
     * @param output Stable FP32 destination, with no epilogue included.
     * @return Backend-owned device argument for the same arithmetic the ordinary M1 dispatch uses.
     */
    inline DecodeProjection prepareDecodeProjection(DeviceId device, const DecodeProjectionWeights &weights,
        int columns, int reduction, float *output)
    {
        if (!device.is_cuda() || columns <= 0 || reduction <= 0 || !output)
            throw std::invalid_argument("Resident CUDA projection requires positive geometry and owned output");
        DecodeProjection d{.output = output, .columns = columns, .reduction = reduction};
        if (const auto *const p = std::get_if<NativeDecodeProjection>(&weights))
        {
            const auto &w = p->weights;
            const auto &hw = cudaHardwareMetadata().at(device.ordinal);
            int ordered = 0, partitions = 0;
            if (!w.valid() || w.n != columns || w.k != reduction || reduction % 32 || !w.source_identity_present ||
                w.blocks_per_row != static_cast<unsigned>(reduction / 32) ||
                !cudaNativeQuantisedGemvTuned_supportsCodebook(w.codebook_id) ||
                !cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(w.arithmeticPolicyCodebookId(), w.n, w.k,
                    hw.sm_count, &ordered, &partitions) || partitions <= 0 ||
                (!ordered && partitions != 1) || static_cast<unsigned>(partitions) > w.blocks_per_row)
                throw std::invalid_argument("Resident CUDA projection has no original native M1 schedule");
            d.native = w;
            d.partitions = static_cast<unsigned>(partitions);
            d.blocksPerPartition = 1u + (w.blocks_per_row - 1u) / d.partitions;
            d.tiles = 1u + (static_cast<unsigned>(columns) - 1u) / 32u;
            d.kind = w.codebook_id == 19u && !w.mins && !w.emins && !w.metadata_layout ? DecodeKind::Q8 : DecodeKind::Native;
            // The Q8_0 tile loads sixteen weight bytes at once. A GPU traps on any other address.
            if (d.kind == DecodeKind::Q8 && (reinterpret_cast<std::uintptr_t>(w.payload) % 16u || reinterpret_cast<std::uintptr_t>(w.scales) % 2u))
                throw std::invalid_argument("Resident CUDA Q8_0 projection requires weights aligned to sixteen bytes");
        }
        else
        {
            const auto &w = std::get<FloatingDecodeProjection>(weights);
            if (!w.weights || w.reduction != reduction || w.columns != columns)
                throw std::invalid_argument("Resident CUDA projection lost its prepared floating weight view");
            d.floatingWeights = w.weights;
            d.tiles = static_cast<unsigned>(columns);
            switch (w.encoding)
            {
                case FloatingDecodeProjection::Encoding::FP32: d.kind = DecodeKind::F32; break;
                case FloatingDecodeProjection::Encoding::FP16: d.kind = DecodeKind::F16; break;
                case FloatingDecodeProjection::Encoding::BF16: d.kind = DecodeKind::BF16; break;
                default: throw std::invalid_argument("Resident CUDA projection has invalid floating encoding");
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

    /** @brief Original 256-thread CUDA tile and FP32 publication for a witnessed live work item. */
    template<bool GeneralNative>
    __device__ __forceinline__ void publishDecodeTile(const DecodeProjection &d, const float *row,
        const std::int8_t *codes, const float *scales, unsigned tile, DecodeProjectionScratch &scratch)
    {
        if (d.packed())
        {
            const unsigned start = tile * 32u;
            const unsigned col = start + (threadIdx.x & 31u);
            const auto value = foldTile32<GeneralNative>(d.native, d.partitions, d.blocksPerPartition, start,
                codes, scales, scratch.native);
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
            default: __trap(); return;
        }
        if (threadIdx.x == 0u) d.output[tile] = value;
        // Warp zero may be reading partials until the final store. Do not
        // allow a later CTA task to recycle that shared bank too early.
        __syncthreads();
    }
} // namespace llaminar2::cuda::retained_projection
