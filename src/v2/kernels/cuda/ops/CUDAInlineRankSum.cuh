/** @file CUDAInlineRankSum.cuh
 * @brief A small FP32 rank-ordered sum whose send and receive run inside the two adjacent resident kernels.
 *
 * Same wire protocol, inbox and progress words as the standalone cudaPeerPushFP32Kernel, so both forms can follow
 * each other on one communicator. The producer kernel stores its partial locally and pushes it as [epoch:32 | word:32]
 * packets. The next kernel on that stream reads its own partial, waits for the peers' packets and adds in ascending
 * rank order. Nothing else may use the communicator between the two halves.
 *
 * One progress lane covers 512 columns. Its epoch is read by both halves and advanced by retire(), after every
 * reader of the grid has finished. A peer can reuse an inbox slot only after two further epochs, and it cannot
 * reach the first of them before this participant has retired and sent again.
 */
#pragma once

#include "CUDAPeerPushBulk.cuh"

namespace llaminar2::cuda::inline_rank_sum
{
    namespace wire = peer_push_row_sharded;
    constexpr unsigned kLaneColumns = 2u * PeerPushLayout::threads;

    /** @return The epoch tag that the open exchange of this column's lane uses. */
    __device__ __forceinline__ unsigned epochOf(const PeerPushBinding &b, unsigned column)
    {
        const auto *flags = b.endpoints[b.rank].flags;
        const auto lane = std::size_t(b.rank) * b.layout.blocks + column / kLaneColumns;
        return static_cast<unsigned>(wire::nextEpoch(__ldcv(flags + lane * PeerPushLayout::flag_stride)));
    }

    /** @return First packet of one source rank in the slot selected by the epoch's parity. */
    __device__ __forceinline__ std::size_t slotOf(const PeerPushBinding &b, unsigned epoch, int source)
    {
        return (std::size_t(epoch & 1u) * b.layout.participants + source) * (b.layout.bank_elements / 2u);
    }

    /** @brief Push one finished local partial to every peer. The caller has stored it locally as well. */
    __device__ __forceinline__ void send(const PeerPushBinding &b, unsigned column, float value, unsigned epoch)
    {
        const auto packet = (std::uint64_t(epoch) << 32) | __float_as_uint(value);
        const auto at = slotOf(b, epoch, b.rank) + column;
#pragma unroll 1
        for (int peer = 0; peer < b.layout.participants; ++peer)
            if (peer != b.rank)
                asm volatile("st.relaxed.sys.global.u64 [%0], %1;"
                             :: "l"(reinterpret_cast<std::uint64_t *>(b.endpoints[peer].inbox) + at), "l"(packet) : "memory");
    }

    /** Packets of the lowest-ranked peer in both slots, requested before the epoch is known. */
    struct FirstLook
    {
        std::uint64_t packet[2];
    };
    /**
     * @brief Request both possible packets together with the epoch that tells which one is current.
     * One after the other they cost two memory trips at the start of the receiving kernel, where everything waits for them. A packet that has not
     * arrived yet carries an older epoch, and receive() polls it as usual.
     */
    __device__ __forceinline__ FirstLook firstLook(const PeerPushBinding &b, unsigned column)
    {
        const auto *inbox = reinterpret_cast<const std::uint64_t *>(b.endpoints[b.rank].inbox);
        FirstLook look;
#pragma unroll
        for (unsigned slot = 0; slot < 2; ++slot)
            asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(look.packet[slot]) : "l"(inbox + slotOf(b, slot, b.rank ? 0 : 1) + column) : "memory");
        return look;
    }

    /** @return The complete sum of one column in ascending rank order. Traps when the communicator aborts. @param look Optional result of firstLook(). */
    __device__ __forceinline__ float receive(const PeerPushBinding &b, unsigned column, float own, unsigned epoch, const FirstLook *look = nullptr)
    {
        const auto *inbox = reinterpret_cast<const std::uint64_t *>(b.endpoints[b.rank].inbox);
        float sum = 0.f;
#pragma unroll 1
        for (int peer = 0; peer < b.layout.participants; ++peer)
        {
            float value = own;
            if (peer != b.rank)
            {
                const auto *from = inbox + slotOf(b, epoch, peer) + column;
                const bool seen = look && peer == (b.rank ? 0 : 1);
                for (unsigned spins = seen ? 0u : 1u;; ++spins)
                {
                    std::uint64_t packet;
                    if (!spins) packet = epoch & 1u ? look->packet[1] : look->packet[0]; // An index would force both words into local memory.
                    else asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(packet) : "l"(from) : "memory");
                    if (static_cast<unsigned>(packet >> 32) == epoch)
                    {
                        value = __uint_as_float(static_cast<unsigned>(packet));
                        break;
                    }
                    if (spins && (spins & 63u) == 0u)
                    {
                        __nanosleep(32u);
                        if ((spins & 4095u) == 0u && *b.abort != 0u) __trap();
                    }
                }
            }
            sum = peer ? __fadd_rn(sum, value) : value;
        }
        return sum;
    }

    /** @brief Close the exchange. One CTA calls this after the grid join that ends the last receive. */
    __device__ __forceinline__ void retire(const PeerPushBinding &b, unsigned columns)
    {
        const unsigned lane = threadIdx.x;
        if (lane * kLaneColumns >= columns) return;
        auto *flag = b.endpoints[b.rank].flags +
                     (std::size_t(b.rank) * b.layout.blocks + lane) * PeerPushLayout::flag_stride;
        __stwt(flag, wire::nextEpoch(__ldcv(flag)));
    }
}
