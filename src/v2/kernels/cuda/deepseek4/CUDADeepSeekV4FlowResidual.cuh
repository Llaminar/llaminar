/** @file CUDADeepSeekV4FlowResidual.cuh
 * @brief One decode row through the hyper-connection cut: stream update, mixers, collapse and RMS norm, without a grid barrier.
 *
 * Phase by phase this costs four trips through global memory, and every one of the 24 mixers reloads all four streams.
 * Here 32 workers own 128 columns each: the eight summation chains 8w..8w+7 of every 256-chain dot product. A worker
 * updates its columns, keeps them in shared memory and runs its chains of all mixers and of the RMS on them. Only partial
 * sums travel, as [launch | value] packets whose tag tells the reader that they are current:
 *
 *   update + chains  ->  25 x 256 partials  ->  fold, coefficients, collapse  ->  256 squares  ->  fold, normalize
 *
 * Each chain still runs over its elements in ascending order, and every fold is the 128, 64, ..., 1 tree of the
 * phase-by-phase program, so all results keep their bits.
 */
#pragma once
#include "CUDADeepSeekV4FlowSignals.cuh"
#include "CUDADeepSeekV4FlowColumns.cuh"

namespace llaminar2::deepseek4::cuda::residual
{
    constexpr unsigned kWorkers = decode_flow::kResidualWorkers, kChains = 8, kSteps = 64, kMixers = decode_flow::ResidualPackets::kMixers, kNorm = kMixers;
    static_assert(kWorkers * kChains == 256u);

    using Packets = decode_flow::ResidualPackets;
    using flow::collect;
    using flow::send;

    struct Scratch
    {
        float weight[kSteps][kMixers][kChains]; ///< This worker's part of all mixer columns.
        float stream[kSteps][kChains];          ///< Updated streams; step = 16 * copy + column / 256.
        float hidden[16][kChains];              ///< This worker's columns of the collapsed row.
        float fold[5][256];
        float coefficient[8];
    };

    /** @brief The common 256-leaf tree on a row in shared memory. One warp; the result is valid in lane zero. */
    __device__ __forceinline__ float foldRow(const float *row)
    {
        const unsigned lane = threadIdx.x & 31u;
        float a[4];
#pragma unroll
        for (unsigned p = 0; p < 4; ++p) a[p] = __fadd_rn(row[lane + 32u * p], row[lane + 32u * p + 128u]);
        float x = __fadd_rn(__fadd_rn(a[0], a[2]), __fadd_rn(a[1], a[3]));
#pragma unroll
        for (int d = 16; d; d >>= 1) x = __fadd_rn(x, __shfl_down_sync(0xffffffffu, x, d));
        return x;
    }

    /**
     * @brief Start copying this worker's mixer weights: eight adjacent words of each step and column.
     * A thread takes both halves of six neighbouring columns of one step, so its twelve copies have constant distances.
     */
    __device__ __forceinline__ void preload(const float *weights, unsigned worker, Scratch &s)
    {
        static_assert(kSteps * kMixers * 2u == 256u * 12u);
        const unsigned step = threadIdx.x >> 2, column = (threadIdx.x & 3u) * 6u;
        const float *const from = weights + std::size_t(column) * 16384u + step * 256u + worker * kChains;
        float *const to = s.weight[step][column];
#pragma unroll
        for (unsigned i = 0; i < 12; ++i) held_columns::copy16(to + i * 4u, from + (i >> 1) * 16384u + (i & 1u) * 4u);
    }

    /**
     * @brief The same copies, issued by the upper half of the block alone. The lower half has the critical requests of update() and must not wait
     * behind 3072 copy requests in the queue of its SM. Lanes 2p and 2p + 1 take the two halves of the eight words of step p, so one instruction
     * asks for sixteen lines instead of thirty-two.
     */
    __device__ __forceinline__ void preloadByUpperHalf(const float *weights, unsigned worker, Scratch &s)
    {
        static_assert(kSteps * 2u == 128u && kChains == 8u);
        const unsigned u = threadIdx.x - 128u, step = u >> 1, half = (u & 1u) * 4u;
        const float *const from = weights + step * 256u + worker * kChains + half;
        float *const to = s.weight[step][0] + half;
#pragma unroll
        for (unsigned c = 0; c < kMixers; ++c) held_columns::copy16(to + c * kChains, from + std::size_t(c) * 16384u);
    }

    /** @brief The block that the streams receive next: a finished row, or partials of all ranks when the graph declared their sum inline. */
    struct Arriving
    {
        const PeerPushBinding &sum;
        const float *row;
        const float *routed = nullptr; ///< Second addend of a finished FFN row. Never together with a declared sum.
        /** Everything that the first memory trip of the kernel brings for one column. */
        struct Request
        {
            float own;
            unsigned epoch;
            ::llaminar2::cuda::inline_rank_sum::FirstLook look;
        };
        __device__ __forceinline__ Request request(unsigned column) const
        {
            Request r;
            r.own = routed ? __fadd_rn(row[column], routed[column]) : row[column];
            if (sum.endpoints)
            {
                r.epoch = ::llaminar2::cuda::inline_rank_sum::epochOf(sum, column);
                r.look = ::llaminar2::cuda::inline_rank_sum::firstLook(sum, column);
            }
            return r;
        }
        __device__ __forceinline__ float receive(unsigned column, const Request &r) const
        {
            return sum.endpoints ? ::llaminar2::cuda::inline_rank_sum::receive(sum, column, r.own, r.epoch, &r.look) : r.own;
        }
    };
    /** @return Output of the preceding FFN. */
    __device__ __forceinline__ Arriving arrivingFFN(const IngressFFN &prior)
    {
        if (prior.cohort.topK) cuda_detail::invalidDeviceState(); // Admission sends route cohorts to the program with phases.
        return {prior.sum, prior.write.block, prior.routed};
    }

    /** @brief For grids in which nobody waits for the streams. */
    struct NoHint
    {
        __device__ __forceinline__ void operator()() const {}
    };
    /**
     * @brief Update this worker's 128 columns of all four streams, and start its weight copies behind the critical requests.
     * @param arrived Called by one thread when its first requests have come back from memory.
     */
    template <class Arrived = NoHint>
    __device__ __forceinline__ void update(const HCWriteArgs &a, const float *weights, unsigned worker, Scratch &s, const Arriving &block, const Arrived &arrived = {}, bool doPreload = true)
    {
        const unsigned t = threadIdx.x, q = t >> 3, j = t & 7u, column = 256u * q + kChains * worker + j;
        float x[4], coefficient = 0.f;
        Arriving::Request request;
        // Everything is requested before the first store: a possible alias would cost one round trip per stream. The twenty
        // coefficients are the same for every column; one thread each brings them into shared memory.
        if (t < 20u) coefficient = t < 4u ? a.post[t] : a.comb[t - 4u];
        if (t < 128u)
        {
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) x[k] = a.trunk[k * 4096u + column];
            request = block.request(column);
        }
        else if (doPreload) preloadByUpperHalf(weights, worker, s);
        const float *const post = s.fold[0], *const comb = s.fold[0] + 4;
        if (t < 20u) s.fold[0][t] = coefficient;
        if (t < 128u)
        {
            asm volatile("bar.sync 1,128;" ::: "memory"); // The coefficients are in shared memory. The upper half is still issuing copies.
            const float value = block.receive(column, request);
            float y[4];
#pragma unroll
            for (unsigned k = 0; k < 4; ++k)
            {
                y[k] = post[k] * value;
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) y[k] = fmaf(comb[4u * i + k], x[i], y[k]);
                s.stream[16u * k + q][j] = y[k];
            }
            if (!t) arrived();
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) a.output[k * 4096u + column] = y[k];
        }
        __syncthreads();
    }
    /** @brief The first cut of the model has no preceding block: read the streams as they are. */
    template <class Arrived = NoHint>
    __device__ __forceinline__ void loadStreams(const float *trunk, const float *weights, unsigned worker, Scratch &s, const Arrived &arrived = {})
    {
        const unsigned t = threadIdx.x, step = (t >> 3) & 31u, j = t & 7u;
        preload(weights, worker, s);
#pragma unroll
        for (unsigned h = 0; h < 2; ++h) s.stream[step + 32u * h][j] = trunk[(step + 32u * h) * 256u + kChains * worker + j];
        if (!t) arrived();
        __syncthreads();
    }

    /** @brief Chains of every mixer and of the RMS over this worker's columns. */
    __device__ __forceinline__ void mix(Packets &packets, unsigned tag, unsigned worker, Scratch &s)
    {
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        const unsigned c = threadIdx.x >> 3, j = threadIdx.x & 7u;
        if (c > kNorm) return;
        float acc = 0.f;
#pragma unroll 16
        for (unsigned step = 0; step < kSteps; ++step)
        {
            const float x = s.stream[step][j];
            acc = fmaf(x, c < kMixers ? s.weight[step][c][j] : x, acc);
        }
        send(packets.partial[c] + kChains * worker + j, tag, acc);
    }

    /**
     * @brief Coefficients of the collapse and this worker's columns of the hidden row.
     * The row leaves without its normalization. That takes the RMS of all columns, so the workers would have to exchange their chains once more.
     * Every reader gets the chains together with the row and reduces them within its own block instead, which saves a trip through global memory.
     */
    __device__ __forceinline__ void collapse(const HCReadArgs &a, Packets &packets, unsigned tag, unsigned worker, Scratch &s)
    {
        const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
        float v[5];
        collect(v, tag, [&](unsigned n) { return packets.partial[n < 4u ? n : kNorm] + t; });
#pragma unroll
        for (unsigned n = 0; n < 5; ++n) s.fold[n][t] = v[n];
        __syncthreads();
        if (warp < 5u)
        {
            const float sum = foldRow(s.fold[warp]);
            if (!lane) s.coefficient[warp] = sum; // four collapse mixers, then the RMS
        }
        __syncthreads();
        if (t < 4u)
        {
            const float rs = cuda_detail::originalRMSInverse(s.coefficient[4], 16384, a.normEps);
            s.fold[0][t] = math::sigmoid(s.coefficient[t] * rs * a.scale[0] + a.base[t]) + a.hcEps;
        }
        __syncthreads();
        if (t < 128u)
        {
            const unsigned q = t >> 3, j = t & 7u;
            float z = 0.f;
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) z = fmaf(s.fold[0][k], s.stream[16u * k + q][j], z);
            packets.collapsed[256u * q + kChains * worker + j] = s.hidden[q][j] = z;
        }
        __syncthreads();
        if (t < kChains)
        {
            float square = 0.f;
#pragma unroll
            for (unsigned q = 0; q < 16; ++q) square = fmaf(s.hidden[q][t], s.hidden[q][t], square);
            packets.square[kChains * worker + t] = square;
        }
    }

    /** @return Factor that normalizes the hidden row, for every thread of a block. @param chain Packets::square of this thread. */
    __device__ __forceinline__ float inverseRMS(const HCReadArgs &a, float chain, float (&scratch)[256])
    {
        return cuda_detail::originalRMSInverse(cuda_detail::reduce256(chain, scratch), 4096, a.outputEps);
    }
    /** @brief Publish the normalized row for later kernels. One block, off the critical path. */
    __device__ __forceinline__ void publishHidden(const HCReadArgs &a, const Packets &packets, float (&scratch)[256])
    {
        const unsigned t = threadIdx.x;
        float x[16], gain[16]; // All loads before the first store: a possible alias would make each of them wait for the last.
#pragma unroll
        for (unsigned k = 0; k < 16; ++k)
        {
            x[k] = packets.collapsed[t + 256u * k];
            gain[k] = a.gain[t + 256u * k];
        }
        const float inverse = inverseRMS(a, packets.square[t], scratch);
#pragma unroll
        for (unsigned k = 0; k < 16; ++k) a.output[t + 256u * k] = x[k] * inverse * gain[k];
    }

    /** @brief Publish all mixer results and the coefficients of the next update. One block, off the critical path. */
    __device__ __forceinline__ void finish(const HCReadArgs &a, const Packets &packets, unsigned tag, float *mixes, float (&fold)[8][256])
    {
        const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
#pragma unroll 1
        for (unsigned part = 0; part < 4; ++part)
        {
            float v[8];
            const unsigned rows = part < 3u ? 8u : 1u;
            collect(v, tag, [&](unsigned n) { return packets.partial[part < 3u ? 8u * part + n : kNorm] + t; });
#pragma unroll
            for (unsigned n = 0; n < 8; ++n) fold[n][t] = v[n];
            __syncthreads();
            if (warp < rows)
            {
                const float sum = foldRow(fold[warp]);
                if (!lane)
                {
                    if (part < 3u) mixes[8u * part + warp] = sum;
                    else fold[7][0] = cuda_detail::originalRMSInverse(sum, 16384, a.normEps);
                }
            }
            __syncthreads();
        }
        const float rs = fold[7][0];
        if (t < 4u) a.post[t] = 2.f * math::sigmoid(mixes[t + 4u] * rs * a.scale[1] + a.base[t + 4u]);
        if (!t) a.comb[0] = rs;
        __syncthreads();
        cuda_detail::finishFour(a);
    }

    /** @brief Compact 28 KB 5-row batched residual scratch: reuses 12 KB double-buffered mixer weights across up to 5 rows in 1 wave. */
    struct BatchedScratch
    {
        static constexpr unsigned kMaxBatch = 5u;
        float weight[2][8][kMixers][kChains];
        float stream[kMaxBatch][kSteps][kChains];
        float hidden[16][kChains];
        float fold[5][256];
        float coefficient[8];
    };

    __device__ __forceinline__ void preloadMixChunk8(const float *weights, unsigned worker, unsigned chunk, BatchedScratch &s)
    {
        const unsigned step = threadIdx.x >> 5, sub = threadIdx.x & 31u, half = sub & 1u, mBase = (sub >> 1);
        const unsigned slot = chunk & 1u;
        const float *const from = weights + (chunk * 8u + step) * 256u + worker * kChains + half * 4u;
        held_columns::copy16(s.weight[slot][step][mBase] + half * 4u, from + std::size_t(mBase) * 16384u);
        if (mBase < 8u)
            held_columns::copy16(s.weight[slot][step][mBase + 16u] + half * 4u, from + std::size_t(mBase + 16u) * 16384u);
        held_columns::closeGroup();
    }

    __device__ __forceinline__ void preloadMixChunk0Upper(const float *weights, unsigned worker, BatchedScratch &s)
    {
        const unsigned u = threadIdx.x - 128u, step = u >> 4, half = u & 1u, mBase = ((u >> 1) & 7u) * 3u;
        const float *const from = weights + std::size_t(mBase) * 16384u + step * 256u + worker * kChains + half * 4u;
        float *const to = s.weight[0][step][mBase] + half * 4u;
#pragma unroll
        for (unsigned k = 0; k < 3u; ++k)
            held_columns::copy16(to + k * kChains, from + std::size_t(k) * 16384u);
        held_columns::closeGroup();
    }

    template <class Arrived = NoHint>
    __device__ __forceinline__ void updateBatchSlot(const HCWriteArgs &a, const float *weights, unsigned worker,
        unsigned slot, bool preloadChunk0, BatchedScratch &s, const Arriving &block, const Arrived &arrived = {})
    {
        const unsigned t = threadIdx.x, q = t >> 3, j = t & 7u, column = 256u * q + kChains * worker + j;
        float x[4], coefficient = 0.f;
        Arriving::Request request;
        if (t < 20u) coefficient = t < 4u ? a.post[t] : a.comb[t - 4u];
        if (t < 128u)
        {
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) x[k] = a.trunk[k * 4096u + column];
            request = block.request(column);
        }
        else if (preloadChunk0) preloadMixChunk0Upper(weights, worker, s);
        const float *const post = s.fold[0], *const comb = s.fold[0] + 4;
        if (t < 20u) s.fold[0][t] = coefficient;
        if (t < 128u)
        {
            asm volatile("bar.sync 1,128;" ::: "memory");
            const float value = block.receive(column, request);
            float y[4];
#pragma unroll
            for (unsigned k = 0; k < 4; ++k)
            {
                y[k] = post[k] * value;
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) y[k] = fmaf(comb[4u * i + k], x[i], y[k]);
                s.stream[slot][16u * k + q][j] = y[k];
            }
            if (!t) arrived();
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) a.output[k * 4096u + column] = y[k];
        }
        __syncthreads();
    }

    template <class Arrived = NoHint>
    __device__ __forceinline__ void loadStreamsBatchSlot(const float *trunk, const float *weights, unsigned worker,
        unsigned slot, bool preloadChunk0, BatchedScratch &s, const Arrived &arrived = {})
    {
        const unsigned t = threadIdx.x, step = (t >> 3) & 31u, j = t & 7u;
        if (preloadChunk0) preloadMixChunk8(weights, worker, 0u, s);
#pragma unroll
        for (unsigned h = 0; h < 2; ++h) s.stream[slot][step + 32u * h][j] = trunk[(step + 32u * h) * 256u + kChains * worker + j];
        if (!t) arrived();
        __syncthreads();
    }

    template <unsigned kBatchCap, class PacketsOf, class TagOf>
    __device__ __forceinline__ void mixBatch(const float *weights, unsigned count, unsigned worker,
        BatchedScratch &s, const PacketsOf &packetsOf, const TagOf &tagOf)
    {
        const unsigned c = threadIdx.x >> 3, j = threadIdx.x & 7u;
        float acc[kBatchCap] = {};
        preloadMixChunk8(weights, worker, 1u, s);
#pragma unroll 1
        for (unsigned chunk = 0; chunk < 8u; ++chunk)
        {
            if (chunk + 1u < 8u) held_columns::awaitAllBut<1>();
            else held_columns::awaitAllBut<0>();
            __syncthreads();
            if (c <= kNorm)
            {
                const unsigned slot = chunk & 1u, base = chunk * 8u;
#pragma unroll 4
                for (unsigned step = 0; step < 8u; ++step)
                {
                    const float w = c < kMixers ? s.weight[slot][step][c][j] : 0.f;
#pragma unroll
                    for (unsigned rr = 0u; rr < kBatchCap; ++rr)
                    {
                        if (rr < count)
                        {
                            const float x = s.stream[rr][base + step][j];
                            acc[rr] = fmaf(x, c < kMixers ? w : x, acc[rr]);
                        }
                    }
                }
            }
            __syncthreads();
            if (chunk + 2u < 8u) preloadMixChunk8(weights, worker, chunk + 2u, s);
        }
        if (c <= kNorm)
        {
#pragma unroll
            for (unsigned rr = 0u; rr < kBatchCap; ++rr)
                if (rr < count) send(packetsOf(rr).partial[c] + kChains * worker + j, tagOf(rr), acc[rr]);
        }
    }

    __device__ __forceinline__ void collapseBatch(const HCReadArgs &a, Packets &packets, unsigned tag,
        unsigned worker, unsigned slot, BatchedScratch &s)
    {
        const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
        float v[5];
        collect(v, tag, [&](unsigned n) { return packets.partial[n < 4u ? n : kNorm] + t; });
#pragma unroll
        for (unsigned n = 0; n < 5; ++n) s.fold[n][t] = v[n];
        __syncthreads();
        if (warp < 5u)
        {
            const float sum = foldRow(s.fold[warp]);
            if (!lane) s.coefficient[warp] = sum;
        }
        __syncthreads();
        if (t < 4u)
        {
            const float rs = cuda_detail::originalRMSInverse(s.coefficient[4], 16384, a.normEps);
            s.fold[0][t] = math::sigmoid(s.coefficient[t] * rs * a.scale[0] + a.base[t]) + a.hcEps;
        }
        __syncthreads();
        if (t < 128u)
        {
            const unsigned q = t >> 3, j = t & 7u;
            float z = 0.f;
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) z = fmaf(s.fold[0][k], s.stream[slot][16u * k + q][j], z);
            packets.collapsed[256u * q + kChains * worker + j] = s.hidden[q][j] = z;
        }
        __syncthreads();
        if (t < kChains)
        {
            float sq = 0.f;
#pragma unroll
            for (unsigned q = 0; q < 16; ++q) { const float z = s.hidden[q][t]; sq = fmaf(z, z, sq); }
            packets.square[kChains * worker + t] = sq;
        }
        __syncthreads();
    }
}
