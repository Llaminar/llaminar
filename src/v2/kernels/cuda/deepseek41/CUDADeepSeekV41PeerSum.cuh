/**
 * @file CUDADeepSeekV41PeerSum.cuh
 * @brief Sums of two cards inside the grids: the producer stores into the memory of the other card, whose next grid adds.
 *
 * The protocol is the shared PeerPushBank. Every exchange goes both ways and lies between two adjacent grids: the attention output
 * between a pre and a post grid, the FFN output between a post grid and the next pre or head grid. Only live rows and slots of routes that
 * a card computed cross the link. Both cards add the same two numbers, so they hold the same streams.
 */
#pragma once

#include "CUDADeepSeekV41Common.cuh"
#include "kernels/cuda/ops/CUDAInlineBankSum.cuh"

namespace llaminar2::deepseek41::cuda_grid
{
/**
 * @brief Columns that one warp copies.
 * @details In a decode step a warp makes one access per lane, so a row crosses the bus or comes from memory with one wait. The rows of a
 * chunk keep all warps busy; there larger pieces save the lookups before each of them.
 */
template <bool Chunk> inline constexpr int kCopyColumns = Chunk ? 1024 : 128;
template <int Width, bool Chunk> inline constexpr int kCopyPieces = (Width + kCopyColumns<Chunk> - 1) / kCopyColumns<Chunk>;
/** @brief Copy piece @p piece of a row of @p Width values; one warp. */
template <int Width, bool Chunk> __device__ __forceinline__ void copyRowPiece(const float *from, float *to, int piece)
{
    static_assert(Width % 4 == 0);
    const auto *const source = reinterpret_cast<const float4 *>(from);
    auto *const target = reinterpret_cast<float4 *>(to);
#pragma unroll 1
    for (int i = piece * (kCopyColumns<Chunk> / 4) + static_cast<int>(threadIdx.x & 31u); i < min((piece + 1) * (kCopyColumns<Chunk> / 4), Width / 4); i += 32) target[i] = source[i];
}

/** @brief Maps an address inside this card's bank to the same operand on the other card. */
struct PeerMemory
{
    std::ptrdiff_t shift;
    template <class T> __device__ __forceinline__ T *of(T *here) const { return reinterpret_cast<T *>(reinterpret_cast<std::uint8_t *>(here) + shift); }
};
/** @brief Before the first read: wait until the other card has stored its part. Every block takes part. */
__device__ __forceinline__ void awaitPeer(const PeerSum &sum)
{
    if (threadIdx.x == 0) cuda::inline_bank_sum::await(sum.peer);
    __syncthreads();
}
/** @brief Behind the last read: give the bank back; the whole grid takes part. */
__device__ __forceinline__ void retirePeer(const PeerSum &sum, cooperative_groups::grid_group &grid)
{
    grid.sync();
    if (blockIdx.x == 0 && threadIdx.x == 0) cuda::inline_bank_sum::retire(sum.peer);
}
/** @brief Before the first store: wait until the other card has read the previous exchange. Every block takes part. */
__device__ __forceinline__ PeerMemory awaitPeerRetired(const PeerSum &sum)
{
    if (threadIdx.x == 0) cuda::inline_bank_sum::awaitRetired(sum.peer);
    __syncthreads();
    return {reinterpret_cast<std::uint8_t *>(cuda::inline_bank_sum::peerBank(sum.peer)) - reinterpret_cast<std::uint8_t *>(sum.bank)};
}
/** @brief Behind the last store: announce the part of this card; the whole grid takes part. */
__device__ __forceinline__ void releaseToPeer(const PeerSum &sum, cooperative_groups::grid_group &grid)
{
    __threadfence_system();
    grid.sync();
    if (blockIdx.x == 0 && threadIdx.x == 0) cuda::inline_bank_sum::publish(sum.peer);
}
/** @return Value @p c of row @p row of @p own, plus the part of the other card when there is one. */
template <int Width> __device__ __forceinline__ float sumOfCards(const float *own, const PeerSum &sum, int row, int c)
{
    const std::size_t at = static_cast<std::size_t>(row) * Width + static_cast<std::size_t>(c);
    return sum ? __fadd_rn(own[at], sum.partial[at]) : own[at];
}
} // namespace llaminar2::deepseek41::cuda_grid
