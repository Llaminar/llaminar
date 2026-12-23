/** @file CUDADeepSeekV4FlowShortlist.cuh
 * @brief The best K keys of one finished score row, found by one block that keeps the whole row in shared memory.
 *
 *   bound   every thread holds up to forty keys. Two of them are at least as good as its second best, so 512 keys of the row are at least as good
 *           as the worst of these second best keys: rank K <= 512 cannot lie below it. Most keys are out before anything is counted.
 *   count   the remaining range is split into 1024 equal buckets of the ordered integer keys. The bucket that holds rank K becomes the next range
 *           until it holds at most 256 keys or a single key value. Four rounds resolve every 32-bit key; ordinary rows need one.
 *   rank    the few keys inside that bucket are ranked exactly, ties by identifier.
 *
 * Thread t holds the identifiers t + 256k. Row k of a warp is therefore one word of the bit mask over all identifiers, and the shortlist
 * leaves in ascending order without sorting. The result does not depend on rounding or on the order of the additions.
 *
 * Every pass is a short loop on purpose. This program runs once per launch and in one block, so its instructions come from memory while all other
 * blocks wait for the result. With the row in registers each pass had to be unrolled forty times: 45 KB of code took 22 us in
 * the kernel, and 8.6 us when the same block ran it a second time.
 */
#pragma once
#include "CUDADeepSeekV4FlowSignals.cuh"

namespace llaminar2::deepseek4::cuda::shortlist
{
    constexpr unsigned kThreads = 256u, kPerThread = 40u, kMaxKeys = kThreads * kPerThread, kMaxWords = kMaxKeys / 32u;
    constexpr unsigned kBuckets = 1024u, kMaxInside = 256u, kMaxPicks = decode_flow::PreAttentionBank::kShortlist, kBatch = 8u;
    static_assert(kPerThread % kBatch == 0);

    struct LeaderBank
    {
        alignas(16) unsigned key[kMaxKeys]; ///< Arrives as scores and stays as ordered keys. Zero: no key.
        unsigned long long order[kMaxInside]; ///< [key | ~identifier]: a larger word wins. Zero where there is no candidate.
        unsigned count[kBuckets], chosen[kMaxWords], inside[kMaxWords], low[8], high[8], sums[8], bucket, need, held;
    };

    /** @return Exclusive sum over the threads before this one, and the total in @p total. */
    __device__ __forceinline__ unsigned prefix(unsigned own, unsigned (&sums)[8], unsigned &total)
    {
        const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
        unsigned inclusive = own;
#pragma unroll
        for (int d = 1; d < 32; d *= 2)
        {
            const unsigned x = __shfl_up_sync(0xffffffffu, inclusive, d);
            if (lane >= unsigned(d)) inclusive += x;
        }
        if (lane == 31u) sums[warp] = inclusive;
        __syncthreads();
        unsigned before = inclusive - own;
        total = 0u;
#pragma unroll
        for (unsigned w = 0; w < 8; ++w)
        {
            if (w < warp) before += sums[w];
            total += sums[w];
        }
        __syncthreads();
        return before;
    }

    /** @brief Clear the counters. The leader does this while it waits for the scores. */
    __device__ __forceinline__ void prepare(LeaderBank &s)
    {
        const unsigned t = threadIdx.x;
#pragma unroll
        for (unsigned k = 0; k < kBuckets / kThreads; ++k) s.count[t + kThreads * k] = 0u;
        s.order[t] = 0ull;
        __syncthreads();
    }

    /**
     * @brief Find the best @p topK of @p visible scores and publish them in ascending order. Requires topK < visible <= kMaxKeys.
     * @param ordered Maps a score to an unsigned key: a better score has a larger key.
     * @param packets Where the readers of this launch wait for the same identifiers.
     * @param soon Runs about a microsecond before the identifiers are sent. Their readers start to poll the packets only then.
     */
    template <class Order, class Soon>
    __device__ __forceinline__ void choose(unsigned visible, unsigned topK, unsigned tag, const float *scores, std::int32_t *selected, flow::Packet *packets, LeaderBank &s,
                                           const Order &ordered, const Soon &soon)
    {
        constexpr unsigned full = 0xffffffffu;
        const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5, rows = (visible + kThreads - 1u) / kThreads;
        // The whole row in one trip. Every thread reads only the words it copied itself.
#pragma unroll 4
        for (unsigned at = t; at < visible; at += kThreads)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(s.key + at))), "l"(scores + at) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        unsigned best = 0u, second = 0u, least = ~0u;
#pragma unroll 1
        for (unsigned row = 0; row < rows; row += kBatch)
        {
            unsigned v[kBatch];
#pragma unroll
            for (unsigned j = 0; j < kBatch; ++j) v[j] = s.key[t + kThreads * (row + j)];
#pragma unroll
            for (unsigned j = 0; j < kBatch; ++j)
            {
                const unsigned at = t + kThreads * (row + j);
                const bool live = at < visible;
                v[j] = live ? max(ordered(__uint_as_float(v[j])), 1u) : 0u;
                second = max(second, min(best, v[j]));
                best = max(best, v[j]);
                if (live) least = min(least, v[j]);
                s.key[at] = v[j];
            }
        }
        /** Calls use(row, key) for all keys of this thread. The key of row k has the identifier t + 256k. */
        const auto eachKey = [&](const auto &use) {
#pragma unroll 1
            for (unsigned row = 0; row < rows; row += kBatch)
            {
                unsigned v[kBatch];
#pragma unroll
                for (unsigned j = 0; j < kBatch; ++j) v[j] = s.key[t + kThreads * (row + j)];
#pragma unroll
                for (unsigned j = 0; j < kBatch; ++j) use(row + j, v[j]);
            }
        };
        unsigned lo = __reduce_min_sync(full, topK <= 2u * kThreads ? second : least), top = __reduce_max_sync(full, best);
        if (!lane)
        {
            s.low[warp] = lo;
            s.high[warp] = top;
        }
        __syncthreads();
#pragma unroll
        for (unsigned w = 0; w < 8; ++w)
        {
            lo = min(lo, s.low[w]);
            top = max(top, s.high[w]);
        }
        lo = max(lo, 1u);
        unsigned need = topK, held, total;
        // Keys above top are chosen, keys below lo are not. Rank K lies between them.
#pragma unroll 1
        for (;;)
        {
            const unsigned range = top - lo, shift = range >> 10 ? 22u - __clz(range) : 0u; // range >> shift < 1024
            eachKey([&](unsigned, unsigned key) {
                if (key - lo <= range) atomicAdd(&s.count[(key - lo) >> shift], 1u);
            });
            __syncthreads();
            unsigned c[4];
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) c[k] = s.count[kBuckets - 1u - 4u * t - k];
            unsigned prior = prefix(c[0] + c[1] + c[2] + c[3], s.sums, total);
#pragma unroll
            for (unsigned k = 0; k < 4; ++k)
            {
                if (prior < need && need <= prior + c[k])
                {
                    s.bucket = kBuckets - 1u - 4u * t - k;
                    s.need = need - prior;
                    s.held = c[k];
                }
                prior += c[k];
            }
            __syncthreads();
            lo += s.bucket << shift;
            top = lo + min(top - lo, (1u << shift) - 1u);
            need = s.need;
            held = s.held;
            if (!shift || held <= kMaxInside) break;
            __syncthreads(); // Everybody has read the three words.
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) s.count[t + kThreads * k] = 0u;
            __syncthreads();
        }
        const bool ranked = held <= kMaxInside;
        unsigned own = 0u;
        const unsigned width = top - lo;
        if (rows < kPerThread)
#pragma unroll 1
            for (unsigned w = kThreads / 32u * rows + t; w < kMaxWords; w += kThreads) s.chosen[w] = s.inside[w] = 0u; // Words without keys.
        eachKey([&](unsigned row, unsigned key) {
            const bool within = key - lo <= width;
            const unsigned above = __ballot_sync(full, key > top), ties = __ballot_sync(full, within);
            own += unsigned(within);
            if (!lane)
            {
                s.chosen[warp + 8u * row] = above;
                s.inside[warp + 8u * row] = ties;
            }
        });
        if (ranked)
        {
            unsigned at = prefix(own, s.sums, total);
            eachKey([&](unsigned row, unsigned key) {
                if (key - lo <= width) s.order[at++] = (static_cast<unsigned long long>(key) << 32) | static_cast<unsigned>(~(t + kThreads * row));
            });
            __syncthreads();
            if (t < held)
            {
                // Eight words at a time, past the end too: a zero never wins. Tested one by one, each read would wait for the last.
                const unsigned long long mine = s.order[t];
                unsigned rank = 0;
#pragma unroll 1
                for (unsigned from = 0; from < held; from += 8u)
                {
                    unsigned long long other[8];
#pragma unroll
                    for (unsigned j = 0; j < 8; ++j) other[j] = s.order[from + j];
#pragma unroll
                    for (unsigned j = 0; j < 8; ++j) rank += unsigned(other[j] > mine);
                }
                const unsigned id = ~static_cast<unsigned>(mine);
                if (rank < need) atomicOr(&s.chosen[id >> 5], 1u << (id & 31u));
            }
            __syncthreads();
        }
        soon();
        // Two neighbouring words per thread keep the identifiers in order.
        const bool holds = 2u * t < kMaxWords;
        if (!ranked)
        {
            // Every key inside has the same value: the lowest identifiers win.
            __syncthreads();
            const unsigned word[2] = {holds ? s.inside[2u * t] : 0u, holds ? s.inside[2u * t + 1u] : 0u};
            const unsigned before = prefix(__popc(word[0]) + __popc(word[1]), s.sums, total);
            unsigned quota = need - min(need, before);
#pragma unroll
            for (unsigned part = 0; part < 2; ++part)
            {
                const unsigned count = __popc(word[part]);
                unsigned rest = word[part];
                for (unsigned skip = min(quota, count); skip; --skip) rest &= rest - 1u; // what remains is not chosen
                if (holds) s.chosen[2u * t + part] |= word[part] ^ rest;
                quota -= min(quota, count);
            }
            __syncthreads();
        }
        const unsigned first = holds ? s.chosen[2u * t] : 0u, next = holds ? s.chosen[2u * t + 1u] : 0u;
        unsigned to = prefix(__popc(first) + __popc(next), s.sums, total);
        const auto pick = [&](unsigned id) {
            selected[to] = std::int32_t(id);
            flow::sendWord(packets + to, tag, id);
            ++to;
        };
        for (unsigned bits = first; bits; bits &= bits - 1u) pick(2u * t * 32u + __ffs(bits) - 1u);
        for (unsigned bits = next; bits; bits &= bits - 1u) pick((2u * t + 1u) * 32u + __ffs(bits) - 1u);
        __syncthreads();
    }
}
