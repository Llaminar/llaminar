/**
 * @file CUDAResidentGroupedExpertTiles.cuh
 * @brief Participant-local native CUDA work ABI for the original grouped expert IMMA phases.
 *
 * One compact work item names one live same-expert row tile. Its physical
 * descriptor selects the arithmetic family directly; there is no rectangular
 * sweep over inactive expert slots or launch of empty codebook families.
 * All scratch and views are borrowed from the original admitted participant.
 */
#pragma once

#include "CUDAGroupedSwiGLUEpilogue.cuh"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::moe
{
    /** @brief Physical geometry shared with 256-thread attention/HC roles in a resident grid. */
    inline constexpr unsigned kResidentGroupedDownColumns = 64u;
    inline constexpr unsigned kResidentGroupedGateUpColumns = 32u;
    inline constexpr unsigned kResidentGroupedImmaThreads = 256u;

    /** @brief Existing device grouping authorities. Allocation capacity is not work. */
    enum class ResidentExpertRows : std::uint8_t { PublishedRoutes, ContiguousShared };

    struct ResidentExpertGroups
    {
        const int *counts;                   ///< Count per original descriptor slot.
        const int *offsets;                  ///< Offset into the compact route slots.
        const std::uint32_t *directory;      ///< Live original expert/row tile ordinals.
        int experts;                         ///< Complete descriptor-table width.
        int slots;                           ///< Checked route extent for address validation.
        ResidentExpertRows layout = ResidentExpertRows::PublishedRoutes;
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
    };

    /** @brief Joined per-tile output binding, live only after both projection warp banks retire. */
    struct ResidentExpertGateUpEpilogue
    {
        std::int8_t *codes;
        float *scales;
        int columnTile, groupedFirst, activeRows, columns;
        float operandLimit;
    };

    /** @brief CTA-exclusive reuse of gate/up and down local storage. */
    struct alignas(16) ResidentExpertIMMAScratch
    {
        // Largest operand is the clamped Gate/Up epilogue: two separate
        // 16x32 FP32 tiles. Disjoint projection warp banks keep the larger
        // codebook live registers out of the resident caller's call frame.
        std::uint32_t storage[2u * kGroupedImmaTileRows * kResidentGroupedGateUpColumns];
        int originalRows[kGroupedImmaTileRows];
        /// Two column groups x four warp partials of 16x32 FP32 (partition-parallel direct tiles).
        float partitionStage[2 * 4 * kGroupedImmaTileRows * 32];
        ResidentExpertGateUpEpilogue gateUp;
        float unusedStreamedSum;
        std::int32_t unusedStreamedDot;
    };

    /** @brief Read the physical expert identity from a validated positive directory prefix. */
    __device__ __forceinline__ int liveResidentExpert(const ResidentExpertGroups &g, unsigned tile)
    {
        if (g.layout == ResidentExpertRows::ContiguousShared) return 0;
        const auto word = g.directory[tile];
        const int expert = static_cast<int>(word & moe_grouped_directory::kExpertMask);
        if (word == UINT32_MAX || expert >= g.experts) __trap();
        return expert;
    }

// One mapping for the admitted physical formats. The catalog is the existing
// standalone IMMA domain, and the switch is CTA-uniform for each live tile.
#define LLAMINAR_RESIDENT_EXPERT_FORMATS(emit) \
    emit(0); emit(4); emit(5); emit(6); emit(7); emit(8); emit(9); emit(10); emit(11); emit(12); \
    emit(13); emit(14); emit(15); emit(16); emit(17); emit(19); emit(kNativeQuantisedIQ4XSSourceScaleCodebook); \
    emit(kNativeQuantisedMXFP4Codebook); emit(kNativeQuantisedQ2_0Codebook)

#define LLAMINAR_RESIDENT_GATE_SYMBOL_(CB) residentExpertGateTile##CB
#define LLAMINAR_RESIDENT_DOWN_SYMBOL_(CB) residentExpertDownTile##CB
#define LLAMINAR_RESIDENT_GATE_SYMBOL(CB) LLAMINAR_RESIDENT_GATE_SYMBOL_(CB)
#define LLAMINAR_RESIDENT_DOWN_SYMBOL(CB) LLAMINAR_RESIDENT_DOWN_SYMBOL_(CB)
#define LLAMINAR_DECLARE_EXPERT_TILE(CB) \
    __device__ void LLAMINAR_RESIDENT_GATE_SYMBOL(CB)(const ResidentExpertGateUp &, const ResidentExpertGroups &, unsigned, unsigned, ResidentExpertIMMAScratch &); \
    __device__ void LLAMINAR_RESIDENT_DOWN_SYMBOL(CB)(const ResidentExpertDown &, const ResidentExpertGroups &, unsigned, unsigned, ResidentExpertIMMAScratch &)
    LLAMINAR_RESIDENT_EXPERT_FORMATS(LLAMINAR_DECLARE_EXPERT_TILE);
#undef LLAMINAR_DECLARE_EXPERT_TILE

__device__ __forceinline__ void publishResidentExpertGateUp(const ResidentExpertGateUp &a, const ResidentExpertGroups &g,
    unsigned tile, unsigned columnTile, ResidentExpertIMMAScratch &scratch)
{
    const int expert = liveResidentExpert(g, tile);
    // Gate and up share the launch family's execution codebook. Physical4
    // and source-scale IQ4_XS remain distinct descriptors in that family.
    const auto gate = a.gate[expert].codebook_id;
    const auto up = a.up[expert].codebook_id;
    const auto physical = gate == 4 && up == kNativeQuantisedIQ4XSSourceScaleCodebook ? up : gate;
    switch (physical)
    {
#define LLAMINAR_RESIDENT_EXPERT_GATE(CB) case CB: LLAMINAR_RESIDENT_GATE_SYMBOL(CB)(a, g, tile, columnTile, scratch); break
        LLAMINAR_RESIDENT_EXPERT_FORMATS(LLAMINAR_RESIDENT_EXPERT_GATE);
#undef LLAMINAR_RESIDENT_EXPERT_GATE
    default: __trap();
    }
    // Join the completed FP32 stripe and lane-zero output binding. The same
    // retained CTA publishes every format's nonlinear output after dispatch.
    __syncthreads();
    const auto &out = scratch.gateUp;
    publishGroupedParallelGateUpActivation<kResidentGroupedGateUpColumns, kResidentGroupedImmaThreads / 32>(
        reinterpret_cast<const float *>(scratch.storage), out.columnTile, out.groupedFirst, out.activeRows,
        out.columns, out.operandLimit, out.codes, out.scales);
    // The following live tile may immediately reuse the projection banks.
    __syncthreads();
}

__device__ __forceinline__ void publishResidentExpertDown(const ResidentExpertDown &a, const ResidentExpertGroups &g,
    unsigned tile, unsigned columnTile, ResidentExpertIMMAScratch &scratch)
{
    const int expert = liveResidentExpert(g, tile);
    switch (a.down[expert].codebook_id)
    {
#define LLAMINAR_RESIDENT_EXPERT_DOWN(CB) case CB: LLAMINAR_RESIDENT_DOWN_SYMBOL(CB)(a, g, tile, columnTile, scratch); break
        LLAMINAR_RESIDENT_EXPERT_FORMATS(LLAMINAR_RESIDENT_EXPERT_DOWN);
#undef LLAMINAR_RESIDENT_EXPERT_DOWN
    default: __trap();
    }
    __syncthreads();
}
} // namespace llaminar2::cuda::moe
