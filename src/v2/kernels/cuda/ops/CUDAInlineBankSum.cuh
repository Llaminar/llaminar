/** @file CUDAInlineBankSum.cuh
 * @brief Device protocol of PeerPushBank: address lookup, publication, wait and retirement.
 *
 * Order within one exchange. Producer: awaitRetired() in every CTA, stores, system fence of every thread, grid join, publish(). Consumer:
 * await() in every CTA before its first read, grid join after the last read, retire(). awaitRetired() keeps a producer from overwriting a bank
 * whose preceding contents the peer still reads.
 */
#pragma once
#include "CUDAPeerPushBulk.cuh"
#include "collective/PeerPushBank.h"

namespace llaminar2::cuda::inline_bank_sum
{
    namespace wire = peer_push_row_sharded;

    /** @return The receive bank of the peer. It is published before the first submission of that participant; until then the caller waits. */
    __device__ __forceinline__ std::uint16_t *peerBank(const PeerPushBinding &b)
    {
        const auto *word = b.endpoints[b.rank].flags + PeerPushBank::line(b.layout, 1 - b.rank) + PeerPushBank::address_word;
        std::uint64_t address;
        for (unsigned spins = 1u; !(address = wire::loadAcquireSysU64(word)); ++spins)
            if (!(spins & 63u))
            {
                __nanosleep(256u);
                if (!(spins & 4095u) && *b.abort != 0u) __trap();
            }
        return reinterpret_cast<std::uint16_t *>(address);
    }

    /** @return The epoch of the open exchange. retire() closes it. */
    __device__ __forceinline__ std::uint64_t openEpoch(const PeerPushBinding &b)
    { return wire::nextEpoch(__ldcv(b.endpoints[b.rank].flags + PeerPushBank::line(b.layout, b.rank))); }

    /** @brief One thread of every CTA waits until the peer has retired every exchange that this participant has retired. Traps on abort. */
    __device__ __forceinline__ void awaitRetired(const PeerPushBinding &b)
    {
        const auto own = __ldcv(b.endpoints[b.rank].flags + PeerPushBank::line(b.layout, b.rank));
        if (wire::pollAcquireFlagEpoch(b.endpoints[1 - b.rank].flags + PeerPushBank::line(b.layout, 1 - b.rank), own, b.abort)) __trap();
    }

    /** @brief One thread of the grid announces the complete bank. */
    __device__ __forceinline__ void publish(const PeerPushBinding &b)
    { wire::storeReleaseSysU64(b.endpoints[1 - b.rank].flags + PeerPushBank::line(b.layout, b.rank), openEpoch(b)); }

    /** @brief One thread of every CTA waits for the peer's bank. Traps when the communicator aborts. */
    __device__ __forceinline__ void await(const PeerPushBinding &b)
    {
        if (wire::pollAcquireFlagEpoch(b.endpoints[b.rank].flags + PeerPushBank::line(b.layout, 1 - b.rank), openEpoch(b), b.abort)) __trap();
    }

    /** @brief Two BF16 sums in FP32, each rounded once to nearest even: the result of the native collective. */
    __device__ __forceinline__ unsigned addPair(unsigned x, unsigned y)
    {
        unsigned word;
        asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(word) :
            "f"(__fadd_rn(__uint_as_float(x & 0xffff0000u), __uint_as_float(y & 0xffff0000u))),
            "f"(__fadd_rn(__uint_as_float(x << 16), __uint_as_float(y << 16))));
        return word;
    }

    /** @brief own += received over the live prefix, eight values per step of a thread and four steps in flight. */
    __device__ __forceinline__ void fold(std::uint16_t *own, const std::uint16_t *received, std::size_t values)
    {
        if ((values | reinterpret_cast<std::uintptr_t>(own) | reinterpret_cast<std::uintptr_t>(received)) & 15u) __trap();
        const std::size_t vectors = values / 8u, stride = std::size_t(gridDim.x) * blockDim.x;
        auto *const to = reinterpret_cast<uint4 *>(own);
        const auto *const from = reinterpret_cast<const uint4 *>(received);
        for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < vectors; i += 4u * stride)
        {
            uint4 x[4], y[4];
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j)
                if (i + j * stride < vectors) { x[j] = to[i + j * stride]; y[j] = from[i + j * stride]; }
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j)
                if (i + j * stride < vectors)
                    to[i + j * stride] = make_uint4(addPair(x[j].x, y[j].x), addPair(x[j].y, y[j].y), addPair(x[j].z, y[j].z), addPair(x[j].w, y[j].w));
        }
    }

    /** @brief One thread of the grid closes the exchange after every reader has finished. */
    __device__ __forceinline__ void retire(const PeerPushBinding &b)
    { wire::storeReleaseSysU64(b.endpoints[b.rank].flags + PeerPushBank::line(b.layout, b.rank), openEpoch(b)); } // Read by the peer.
}
