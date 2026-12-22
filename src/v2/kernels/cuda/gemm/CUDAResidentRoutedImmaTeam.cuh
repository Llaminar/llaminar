/**
 * @file CUDAResidentRoutedImmaTeam.cuh
 * @brief CTA-local operand delivery and fragment arithmetic for resident routed teams.
 *
 * Both the general codebook bodies and the wide direct-format phase use the
 * same per-team dynamic bank, named barrier and signed K32 integer dot.
 * A team-local bank view starts at its admitted geometry offset and must
 * retire before that team accepts another ticket.
 */
#pragma once

#include "CUDAResidentRoutedImma.cuh"

namespace llaminar2::cuda::moe::routed_imma_team
{
    using Geometry = ResidentRoutedImmaGeometry;
    inline constexpr auto kGeometry = Geometry::compiled();
    inline constexpr int kThreads = Geometry::teamThreads;

    /** @brief Join just one of the two independently branching teams. */
    __device__ __forceinline__ void join(unsigned team)
    {
        asm volatile("bar.sync %0, %1;" :: "r"(team + 1), "n"(kThreads) : "memory");
    }

    /** @brief Each eight-row ldmatrix group touches all eight 16-byte banks once. */
    __device__ __forceinline__ int swizzled(int row, int word)
    { return row * 8 + (word ^ (row & 4)); }

    /** @brief Copy an exact naturally aligned operand, zero-filling its partial fragment. */
    template<int Bytes>
    __device__ __forceinline__ void copyOperand(void *dst, const void *src, bool live)
    {
        const auto address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
        if constexpr (Bytes == 16)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(address), "l"(src), "r"(live ? Bytes : 0) : "memory");
        else
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(address), "l"(src), "r"(live ? Bytes : 0) : "memory");
    }

    /** @brief Read a swizzled team-local m16 by K32 signed activation fragment. */
    __device__ __forceinline__ void readA(uint32_t (&a)[4], const uint32_t *p, int lane)
    {
        const auto addr=static_cast<uint32_t>(__cvta_generic_to_shared(p+swizzled(lane&15,(lane>>4)*4)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
            : "=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]) : "r"(addr));
    }

    /** @brief Read one predecoded swizzled shared weight fragment. */
    __device__ __forceinline__ void readB(uint32_t (&b)[2], const uint32_t *p, int lane)
    {
        const auto addr=static_cast<uint32_t>(__cvta_generic_to_shared(p+swizzled(lane&7,((lane>>3)&1)*4)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
            : "=r"(b[0]),"=r"(b[1]) : "r"(addr));
    }

    /** @brief Exact signed K32 dot; do not contract distinct blocks into the integer accumulator. */
    __device__ __forceinline__ void multiply(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
    {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
            : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3])
            : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1),"r"(0));
    }

    /** @return This team's region of the calling entry's admitted dynamic bank. */
    __device__ __forceinline__ unsigned char *teamBank(unsigned team)
    {
        extern __shared__ __align__(16) unsigned char routedTeamBank[];
        return routedTeamBank+team*kGeometry.teamScratchBytes;
    }
}
