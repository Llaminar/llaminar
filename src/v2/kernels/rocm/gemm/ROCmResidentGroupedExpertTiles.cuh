/**
 * @file ROCmResidentGroupedExpertTiles.cuh
 * @brief Participant-local native HIP work ABI for the original DeepSeek-V4 grouped expert phases.
 *
 * One compact work item names one live same-expert row tile. The shared
 * packed directory ABI (MoEGroupedDirectory.h) owns the tile encoding; this
 * file owns only the HIP execution of an admitted tile. Compute uses the
 * canonical ROCm decoder authority with the per-descriptor ascending K
 * partition plan, so no rectangular sweep over inactive expert slots or
 * empty codebook family is ever launched.
 */
#pragma once

#include "ROCmNativeQuantisedResidentBK64.h"
#include "kernels/common/MoEGroupedDirectory.h"
#include "kernels/common/MoEGroupedSourceRows.h"
#include "kernels/common/DeviceSwiGLUNumericalContract.h"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "kernels/rocm/gemm/ROCmRetainedKpartProjection.cuh"

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::moe
{
    /** @brief Physical geometry shared with 256-thread attention/HC roles in a resident grid. */
    inline constexpr unsigned kResidentGroupedDownColumns = 64u;
    inline constexpr unsigned kResidentGroupedGateUpColumns = 32u;
    inline constexpr unsigned kResidentGroupedImmaThreads = 256u;
    inline constexpr unsigned kGroupedImmaTileRows = 16u;

    /** @brief Original table-wide partition count from the deepseek4 post admission. */
    using ResidentExpertPartitionPlan = int;
    /** @brief Return the conservative graph-captured directory capacity (shared ABI). */
    [[nodiscard]] inline constexpr std::size_t groupedResidentDirectoryEntries(
        std::size_t total_slots, std::size_t num_experts) noexcept
    {
        total_slots = std::max<std::size_t>(1, total_slots);
        num_experts = std::max<std::size_t>(1, num_experts);
        const std::size_t active_expert_bound = std::min(total_slots, num_experts);
        return std::min(total_slots,
            active_expert_bound + (total_slots + kGroupedImmaTileRows - 1u) / kGroupedImmaTileRows);
    }

    /** @brief Physical layout of the original graph-owned grouped directory bank. */
    struct GroupedResidentDirectoryStorage
    {
        static constexpr std::size_t kTileOffset = 1u;
        std::size_t tileCapacity;

        [[nodiscard]] static constexpr GroupedResidentDirectoryStorage forGeometry(
            std::size_t slots, std::size_t experts) noexcept
        { return {groupedResidentDirectoryEntries(slots, experts)}; }
        [[nodiscard]] constexpr std::size_t words() const noexcept { return kTileOffset + tileCapacity; }
    };

    /** @brief Existing device grouping authorities. Allocation capacity is not work. */
    struct ResidentExpertGroups
    {
        const int *counts;                   ///< Count per original descriptor slot.
        const int *offsets;                  ///< Offset into the compact route slots.
        const std::uint32_t *directory;      ///< Live original expert/row tile ordinals.
        int experts;                         ///< Complete descriptor-table width.
        int slots;                           ///< Checked route extent for address validation.
    };

    /** @brief Borrowed gate/up and nonlinear epilogue for the original grouped expert paths. */
    struct ResidentExpertGateUp
    {
        const std::int8_t *hiddenCodes;
        const float *hiddenScales;
        MoEGroupedSourceRows sourceRows;
        const DeviceNativeQuantisedMatrixDesc *gate;
        const DeviceNativeQuantisedMatrixDesc *up;
        std::int8_t *swigluCodes;
        float *swigluScales;
        int columns, reduction, parts;
        float operandLimit;                   ///< Original authored routed/shared clamp; zero is distinct.
        ::llaminar2::NativeEmbeddingIQTables tables;
    };

    /** @brief Original grouped down output; canonical scatter consumes the compact bank later. */
    struct ResidentExpertDown
    {
        const std::int8_t *swigluCodes;
        const float *swigluScales;
        const DeviceNativeQuantisedMatrixDesc *down;
        const float *weights;                 ///< Null only for original raw-cohort publication.
        float *output;
        int columns, reduction, parts;
        ::llaminar2::NativeEmbeddingIQTables tables;
    };

    /** @brief CTA-exclusive reuse of gate/up output, down output and the K32 fold. */
    struct alignas(16) ResidentExpertIMMAScratch
    {
        float gateUp[2u * kGroupedImmaTileRows * kResidentGroupedGateUpColumns];
        float down[kGroupedImmaTileRows * kResidentGroupedDownColumns];
    };

    /** @brief Store one packet and its FP32 scale with the original warp XOR tree. */
    __device__ __forceinline__ void publishResidentExpertK32(float value, std::int8_t *codes, float *scaleOut, int lane)
    {
        namespace q8 = llaminar2::device_q8_activation_contract;
        float maximum = q8::maximumAbsoluteValue(value, 0.0f);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            maximum = q8::maximumAbsoluteValue(maximum,
                __shfl_xor_sync(0xffffffffffffffffull, maximum, mask, 32));
        const float scale = q8::scale(maximum);
        if (lane == 0) *scaleOut = scale;
        codes[lane] = static_cast<std::int8_t>(q8::quantize(value, scale));
    }

    /** @brief Read the physical expert identity from a validated positive directory prefix. */
    __device__ __forceinline__ int liveResidentExpert(const ResidentExpertGroups &g, unsigned tile)
    {
        const auto word = g.directory[tile];
        const int expert = static_cast<int>(word & moe_grouped_directory::kExpertMask);
        if (word == UINT32_MAX || expert >= g.experts) __builtin_trap();
        return expert;
    }

    /** @brief Decode and validate the device-owned positive tile, not a bucket coordinate. */
    __device__ __forceinline__ void resolveResidentImmaTile(const ResidentExpertGroups &g, unsigned tile,
        int &expert, int &count, int &groupOffset, int &firstRow)
    {
        const auto word = g.directory[tile];
        expert = static_cast<int>(word & moe_grouped_directory::kExpertMask);
        firstRow = static_cast<int>(word >> moe_grouped_directory::kExpertBits);
        if (word == UINT32_MAX || expert >= g.experts) __builtin_trap();
        count = g.counts[expert];
        groupOffset = g.offsets[expert];
        if (count <= 0 || firstRow >= count || groupOffset < 0 || count > g.slots ||
            groupOffset > g.slots - count) __builtin_trap();
    }

    /** @brief One original source activation row (token row) for a grouped route slot. */
    __device__ __forceinline__ int sourceRowForGrouped(const MoEGroupedSourceRows &source, int groupedSlot)
    { return source.sourceRow(groupedSlot); }

    /**
     * @brief Publish a stable positive-work directory from the original grouped plan.
     * @param g Admitted expert identities and exact grouped route counts/offsets.
     * @param out Existing device-only bank overwritten up to its live extent, including zero.
     * @param scan Scratch of the one control CTA in the surrounding resident kernel.
     * @details Each integer count owns one interval and experts retain the
     * original descriptor order. No sentinel-tail scan or capacity clearing.
     */
    __device__ __forceinline__ void buildLiveExpertDirectory(const ResidentExpertGroups &g,
        std::uint32_t *tiles, unsigned *extent, unsigned capacity,
        unsigned (&scan)[kResidentGroupedImmaThreads])
    {
        constexpr unsigned threads = kResidentGroupedImmaThreads;
        unsigned base = 0u;
        for (auto first = 0u; first < static_cast<unsigned>(g.experts); first += threads)
        {
            const auto tid = threadIdx.x;
            const auto expertID = first + tid;
            const int count = expertID < static_cast<unsigned>(g.experts) ? g.counts[expertID] : 0;
            if (count < 0 || count > g.slots) __builtin_trap();
            const auto n = static_cast<unsigned>(count) / kGroupedImmaTileRows +
                (static_cast<unsigned>(count) % kGroupedImmaTileRows != 0u);
            scan[tid] = n;
            __syncthreads();
            for (unsigned stride = 1u; stride < threads; stride <<= 1u)
            {
                const auto addend = tid < stride ? 0u : scan[tid - stride];
                __syncthreads();
                scan[tid] += addend;
                __syncthreads();
            }
            const auto batch = scan[threads - 1u];
            if (batch > capacity - base) __builtin_trap();
            const auto offset = base + scan[tid] - n;
            for (auto tile = 0u; tile < n; ++tile)
            {
                const auto row = tile * kGroupedImmaTileRows;
                if (row >= moe_grouped_directory::kMaximumRows) __builtin_trap();
                tiles[offset + tile] = (row << moe_grouped_directory::kExpertBits) | expertID;
            }
            base += batch;
            __syncthreads(); // All lanes consumed this exact scan before a new expert batch may reuse it.
        }
        if (threadIdx.x == 0u) *extent = base;
    }

    /** @brief Sum the ordered K partitions of one original column (the ROCm M1 fold). */
    __device__ __forceinline__ float residentExpertColumnDot(const DeviceNativeQuantisedMatrixDesc &w,
        const std::int8_t *codes, const float *scales, unsigned columnBase, unsigned col,
        unsigned blocks, int parts, ::llaminar2::rocm_q8_residual::NativeDecoder &decoder)
    {
        float value = 0.0f;
        const unsigned partitions = static_cast<unsigned>(parts > 0 ? parts : 1);
        const unsigned bps = blocks / partitions + (blocks % partitions != 0u);
#pragma unroll 1
        for (unsigned p = 0u; p < partitions; ++p)
        {
            const unsigned blkBegin = p * bps;
            const unsigned blkEnd = std::min(blocks, blkBegin + bps);
            float part = 0.0f;
#pragma unroll 1
            for (unsigned b = blkBegin; b < blkEnd; ++b)
                part = __fadd_rn(part, retained_projection::retainedNativeQuantisedBlockDynamic(
                    w, b, columnBase + col,
                    reinterpret_cast<const std::int8_t *>(codes) + b * 32u, scales[b], decoder));
            value = __fadd_rn(value, part);
        }
        return value;
    }

    /** @brief Run the original Gate/Up arithmetic and the exact clamped K32 publication. */
    __device__ __forceinline__ void publishResidentExpertGateUp(const ResidentExpertGateUp &a,
        const ResidentExpertGroups &g, unsigned tile, unsigned columnTile, ResidentExpertIMMAScratch &scratch)
    {
        int expert = 0, count = 0, groupOffset = 0, firstRow = 0;
        resolveResidentImmaTile(g, tile, expert, count, groupOffset, firstRow);
        const auto *const gate = &a.gate[expert];
        const auto *const up = &a.up[expert];
        const unsigned blocks = static_cast<unsigned>(a.reduction / 32);
        const unsigned local = threadIdx.x; // 2 rounds over the 16x32 tile (512 cells / 256 threads)
        ::llaminar2::rocm_q8_residual::NativeDecoder decoder(a.tables);
        for (unsigned round = 0u; round < 2u; ++round)
        {
            const unsigned cell = local + kResidentGroupedImmaThreads * round;
            const unsigned localRow = cell / kResidentGroupedGateUpColumns;
            const unsigned col = cell % kResidentGroupedGateUpColumns;
            const bool active = columnTile * kResidentGroupedGateUpColumns + col < static_cast<unsigned>(a.columns);
            const int groupedSlot = groupOffset + firstRow + static_cast<int>(localRow);
            const int source = groupedSlot < count ? sourceRowForGrouped(a.sourceRows, groupedSlot) : -1;
            float gateValue = 0.0f, upValue = 0.0f;
            if (active && source >= 0)
            {
                const auto *const codes = a.hiddenCodes + static_cast<std::size_t>(source) * blocks * 32u;
                const auto *const scales = a.hiddenScales + static_cast<std::size_t>(source) * blocks;
                gateValue = residentExpertColumnDot(*gate, codes, scales, columnTile * kResidentGroupedGateUpColumns,
                    col, blocks, a.parts, decoder);
                upValue = residentExpertColumnDot(*up, codes, scales, columnTile * kResidentGroupedGateUpColumns,
                    col, blocks, a.parts, decoder);
            }
            scratch.gateUp[localRow * kResidentGroupedGateUpColumns + col] = gateValue;
            scratch.gateUp[kGroupedImmaTileRows * kResidentGroupedGateUpColumns +
                localRow * kResidentGroupedGateUpColumns + col] = upValue;
        }
        __syncthreads();
        // The epilogue owns one 32-lane warp per (row, quant block); K32 width is one block per row here.
        const auto outputBlocks = (static_cast<unsigned>(a.columns) + 31u) / 32u;
        const int warp = static_cast<int>(threadIdx.x >> 5u);
        const int lane = static_cast<int>(threadIdx.x & 31u);
        const unsigned tasks = static_cast<unsigned>(kGroupedImmaTileRows) * outputBlocks;
        for (auto task = static_cast<unsigned>(warp); task < tasks; task += kResidentGroupedImmaThreads / 32u)
        {
            const unsigned localRow = task / outputBlocks;
            const unsigned quantBlock = task % outputBlocks;
            const unsigned col = quantBlock * 32u + static_cast<unsigned>(lane);
            const bool active = columnTile * kResidentGroupedGateUpColumns + col < static_cast<unsigned>(a.columns);
            const int groupedSlot = groupOffset + firstRow + static_cast<int>(localRow);
            const bool rowActive = groupedSlot < count;
            const float gateValue = rowActive ? scratch.gateUp[localRow * kResidentGroupedGateUpColumns + col] : 0.0f;
            const float upValue = rowActive ? scratch.gateUp[kGroupedImmaTileRows * kResidentGroupedGateUpColumns +
                localRow * kResidentGroupedGateUpColumns + col] : 0.0f;
            const float value = active && rowActive
                ? llaminar2::device_swiglu_contract::swigluValue(gateValue, upValue, a.operandLimit) : 0.0f;
            const auto scaleBase = static_cast<std::size_t>(groupOffset + firstRow + localRow) * outputBlocks + quantBlock;
            if (rowActive)
                publishResidentExpertK32(value,
                    a.swigluCodes + static_cast<std::size_t>(groupOffset + firstRow + localRow) * a.columns + col,
                    a.swigluScales + scaleBase, lane);
        }
        __syncthreads();
    }

    /** @brief Run the original grouped Down fold and ordered route-weight publication. */
    __device__ __forceinline__ void publishResidentExpertDown(const ResidentExpertDown &a,
        const ResidentExpertGroups &g, unsigned tile, unsigned columnTile, ResidentExpertIMMAScratch &scratch)
    {
        int expert = 0, count = 0, groupOffset = 0, firstRow = 0;
        resolveResidentImmaTile(g, tile, expert, count, groupOffset, firstRow);
        const auto *const down = &a.down[expert];
        const unsigned blocks = static_cast<unsigned>(a.reduction / 32);
        const unsigned local = threadIdx.x; // 4 rounds over the 16x64 tile (1024 cells / 256 threads)
        ::llaminar2::rocm_q8_residual::NativeDecoder decoder(a.tables);
        for (unsigned round = 0u; round < 4u; ++round)
        {
            const unsigned cell = local + kResidentGroupedImmaThreads * round;
            const unsigned localRow = cell / kResidentGroupedDownColumns;
            const unsigned col = cell % kResidentGroupedDownColumns;
            const bool active = columnTile * kResidentGroupedDownColumns + col < static_cast<unsigned>(a.columns);
            const int groupedSlot = groupOffset + firstRow + static_cast<int>(localRow);
            float value = 0.0f;
            if (active && groupedSlot < count)
            {
                const auto *const codes = a.swigluCodes + static_cast<std::size_t>(groupedSlot) * a.reduction;
                const auto *const scales = a.swigluScales + static_cast<std::size_t>(groupedSlot) * blocks;
                value = residentExpertColumnDot(*down, codes, scales, columnTile * kResidentGroupedDownColumns,
                    col, blocks, a.parts, decoder);
            }
            scratch.down[localRow * kResidentGroupedDownColumns + col] = value;
        }
        __syncthreads();
        for (unsigned round = 0u; round < 4u; ++round)
        {
            const unsigned cell = local + kResidentGroupedImmaThreads * round;
            const unsigned localRow = cell / kResidentGroupedDownColumns;
            const unsigned col = cell % kResidentGroupedDownColumns;
            const int groupedSlot = groupOffset + firstRow + static_cast<int>(localRow);
            const bool active = columnTile * kResidentGroupedDownColumns + col < static_cast<unsigned>(a.columns) &&
                groupedSlot < count;
            const float value = scratch.down[localRow * kResidentGroupedDownColumns + col];
            if (active)
            {
                const float weighted = a.weights ? value * a.weights[groupedSlot] : value;
                a.output[static_cast<std::size_t>(groupedSlot) * a.columns + col] = weighted;
            }
        }
        __syncthreads();
    }
} // namespace llaminar2::rocm::moe
