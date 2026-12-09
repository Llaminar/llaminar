/**
 * @file CUDAResidentRoutedImma.cuh
 * @brief Participant-local big-row routed IMMA phases for the cooperative post program.
 *
 * Two 128-thread teams take independent live tickets. A team never uses a
 * CTA-wide barrier: the enclosing program joins the CTA only after both teams
 * have returned, then orders Gate/Up publication before Down with its grid join.
 * Operands and the nonlinear projection bank borrow CTA dynamic shared memory;
 * no tile or graph stores a pointer to a previous team's scratch.
 */
#pragma once

#include "CUDAResidentGroupedExpertTiles.cuh"

namespace llaminar2::cuda::moe
{
    /** @brief Physical capacities; warp groups in a ragged ticket are only issued for live rows. */
    struct ResidentRoutedImmaGeometry
    {
        unsigned projectionColumns; ///< Gate or Up ticket width; Down owns twice this width.
        unsigned rowCapacity;       ///< Device directory interval and maximum live rows per team.
        unsigned teamScratchBytes;
        static constexpr unsigned teamThreads=128, teams=2;

        /** @brief Identical host admission and compiled device-geometry selection. */
        [[nodiscard]] __host__ __device__ static constexpr ResidentRoutedImmaGeometry forSm(int major, int minor) noexcept
        {
            // Hopper can retain more expert rows and prefetch more K32
            // blocks per team. Smaller-bank targets use the same arithmetic
            // and independently consume narrower row/column intervals.
            if (major == 9 && minor == 0) return {32, 64, 70 * 1024};
            return {32, 32, 31 * 1024};
        }

        /** @return Geometry selected by the code generator, not the physical device of a possible PTX JIT. */
        [[nodiscard]] __host__ __device__ static constexpr ResidentRoutedImmaGeometry compiled() noexcept
        {
#if defined(__CUDA_ARCH__)
            return forSm(__CUDA_ARCH__/100,(__CUDA_ARCH__%100)/10);
#else
            return forSm(8,0);
#endif
        }

        [[nodiscard]] __host__ __device__ constexpr unsigned sharedBytes() const noexcept
        { return teams * teamScratchBytes; }

        constexpr bool operator==(const ResidentRoutedImmaGeometry &) const noexcept = default;
    };

    /** @brief Exactly one admitted expert/row interval in the enclosing device-owned directory. */
    struct ResidentRoutedImmaTicket
    {
        int expert;
        int firstGroupedRow;
        int liveRows;
        int column;
    };

// Keep the single team-uniform format branch in the caller, with one flat
// device ABI boundary. A wrapper calling another linked function would force
// argument and live-accumulator traffic through the private call frame.
#define LLAMINAR_ROUTED_GATE_TILE_(CB) residentRoutedImmaGate##CB
#define LLAMINAR_ROUTED_DOWN_TILE_(CB) residentRoutedImmaDown##CB
#define LLAMINAR_ROUTED_GATE_TILE(CB) LLAMINAR_ROUTED_GATE_TILE_(CB)
#define LLAMINAR_ROUTED_DOWN_TILE(CB) LLAMINAR_ROUTED_DOWN_TILE_(CB)
#define LLAMINAR_DECLARE_ROUTED_TILE(CB) \
    __device__ void LLAMINAR_ROUTED_GATE_TILE(CB)(const ResidentExpertGateUp &, int,int,int,int,unsigned); \
    __device__ void LLAMINAR_ROUTED_DOWN_TILE(CB)(const ResidentExpertDown &, int,int,int,int,unsigned)
    LLAMINAR_RESIDENT_EXPERT_FORMATS(LLAMINAR_DECLARE_ROUTED_TILE);
#undef LLAMINAR_DECLARE_ROUTED_TILE

    /** @brief Publish the two completed Gate/Up projections using the same team's partition bank. */
    __device__ void publishRoutedGateUpSwiGLU(const ResidentExpertGateUp &, int firstGroupedRow, int liveRows,
        int column, unsigned team);

    /** @brief Execute the original Gate/Up → clamp → SwiGLU → Q8 arithmetic on one positive ticket. */
    __device__ __forceinline__ void publishResidentRoutedImmaGateUp(const ResidentExpertGateUp &a, ResidentRoutedImmaTicket t,
        unsigned team)
    {
        const auto g=a.gate[t.expert].codebook_id, u=a.up[t.expert].codebook_id;
        const auto codebook=g==4 && u==kNativeQuantisedIQ4XSSourceScaleCodebook ? u : g;
        switch(codebook)
        {
#define LLAMINAR_SELECT_ROUTED_GATE(CB) case CB: LLAMINAR_ROUTED_GATE_TILE(CB)(a,t.expert,t.firstGroupedRow,t.liveRows,t.column,team); break
            LLAMINAR_RESIDENT_EXPERT_FORMATS(LLAMINAR_SELECT_ROUTED_GATE);
#undef LLAMINAR_SELECT_ROUTED_GATE
        default: __trap();
        }
        publishRoutedGateUpSwiGLU(a,t.firstGroupedRow,t.liveRows,t.column,team);
    }

    /** @brief Execute canonically ordered Down and its optional post-fold route multiply. */
    __device__ __forceinline__ void publishResidentRoutedImmaDown(const ResidentExpertDown &a, ResidentRoutedImmaTicket t,
        unsigned team)
    {
        switch(a.down[t.expert].codebook_id)
        {
#define LLAMINAR_SELECT_ROUTED_DOWN(CB) case CB: LLAMINAR_ROUTED_DOWN_TILE(CB)(a,t.expert,t.firstGroupedRow,t.liveRows,t.column,team); break
            LLAMINAR_RESIDENT_EXPERT_FORMATS(LLAMINAR_SELECT_ROUTED_DOWN);
#undef LLAMINAR_SELECT_ROUTED_DOWN
        default: __trap();
        }
    }
}
