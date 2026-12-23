/** @file CUDADeepSeekV4FlowColumns.cuh
 * @brief Decode projections whose weights wait in shared memory and registers when their input arrives.
 *
 * Between two projections a few blocks run short dependent phases while all others wait and HBM is idle. The waiting blocks copy their
 * next weights into shared memory meanwhile: cp.async needs no data registers. A slot is refilled as soon as its column has been used, so
 * the stream never stops for one column. Each thread keeps its input values in registers over all of its columns; re-reading an FP32 row
 * per column would move twice the bytes of the weights. Chains and folds are those of twinColumn(), so results are bit-identical.
 */
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace llaminar2::deepseek4::cuda::held_columns
{
    // What fits into the shared memory and the registers of three blocks per SM. Few copies travel at a time: 32 KB per SM already reach the
    // bandwidth of HBM, and a longer queue only delays the short dependent requests of the other blocks.
    constexpr unsigned kRowSlots = 4;                  ///< Columns of the normalized row that wait per team of 128 threads.
    constexpr unsigned kRowRound = 4;                  ///< Columns per team between two folds.
    constexpr unsigned kQuerySlots = 4, kQueryTail = 2; ///< Query columns per warp that wait in shared memory and in registers.
    constexpr unsigned kOutputSlots = 9, kOutputTail = 4; ///< Steps of the low-rank output projection (of 16) that wait there.
    constexpr unsigned kAhead = 1;                     ///< Slots that travel while a ring is streaming.

    /**
     * Registers are a second buffer. A block that waits for its input uses almost none of them, and forty per thread hold 40 KB, more than
     * half of what its shared memory holds. Products read them directly.
     */
    __device__ __forceinline__ unsigned issuePair(const void *from)
    {
        unsigned v;
        asm volatile("ld.global.u32 %0,[%1];" : "=r"(v) : "l"(from));
        return v;
    }
    /** @brief Wait until these loads have arrived, so that a holding block never has more than a few requests in flight. */
    template <unsigned N> __device__ __forceinline__ void awaitPairs(const unsigned (&v)[N])
    {
        unsigned all = 0u;
#pragma unroll
        for (unsigned i = 0; i < N; ++i) all ^= v[i];
        if (all == 0x5bd1e995u) asm volatile("fence.acq_rel.cta;" ::: "memory"); // harmless; it only makes the values needed here
    }
    __device__ __forceinline__ void copy16(void *to, const void *from)
    {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(to))), "l"(from) : "memory");
    }
    __device__ __forceinline__ void closeGroup() { asm volatile("cp.async.commit_group;" ::: "memory"); }
    /** @brief Wait until at most @p Pending of this thread's latest groups are still in flight. */
    template <unsigned Pending> __device__ __forceinline__ void awaitAllBut()
    {
        asm volatile("cp.async.wait_group %0;" :: "n"(Pending) : "memory");
    }
    __device__ __forceinline__ float lower(unsigned pair) { return __uint_as_float(pair << 16); }
    __device__ __forceinline__ float upper(unsigned pair) { return __uint_as_float(pair & 0xffff0000u); }

    struct Column
    {
        const unsigned short *weights = nullptr;
        float *output = nullptr;
    };

    // ---- normalized wave: K=4096, tiles of eight columns, two teams of 128 threads per block
    struct NormalizedScratch
    {
        static constexpr unsigned kRound = kRowRound; // columns per team between two folds
        unsigned char ring[2][kRowSlots][8192];
        float parts[2 * kRound][256];
    };
    /** @return Column @p index of the wave; no weights for the padding of a projection's last tile. */
    template <class Wave> __device__ __forceinline__ Column normalizedColumn(const Wave &wave, unsigned index)
    {
        // Query A, then what the shortlist needs (its head weights and its own state), then raw and attention state.
        unsigned tile = index / 8u, order = wave.count == 7u ? 0x3216540u : 0x6543210u;
        while (tile >= wave.projections[order & 7u].tiles)
        {
            tile -= wave.projections[order & 7u].tiles;
            order >>= 4;
        }
        const auto &p = wave.projections[order & 7u];
        const unsigned column = tile * 8u + index % 8u;
        if (column >= static_cast<unsigned>(p.columns)) return {};
        return {static_cast<const unsigned short *>(p.floatingWeights) + std::size_t(column) * 4096u, p.output + column};
    }
    template <class Weights>
    __device__ __forceinline__ void issueTeam(const Weights &weights, unsigned total, NormalizedScratch &s, unsigned index, unsigned slot)
    {
        const unsigned t = threadIdx.x & 127u, team = threadIdx.x >> 7;
        if (index < total)
            if (const auto *from = reinterpret_cast<const char *>(weights(index)))
#pragma unroll
                for (unsigned q = 0; q < 4; ++q) copy16(s.ring[team][slot] + q * 2048u + t * 16u, from + q * 2048u + t * 16u);
        closeGroup(); // An empty group keeps the number of open groups constant at the end of the stream.
    }
    /** @brief Wait for the oldest unread slot of a ring: at most @p later (0..3) younger ones may still travel. */
    __device__ __forceinline__ void awaitSlot(unsigned later)
    {
        if (later >= 3u) awaitAllBut<3>();
        else if (later == 2u) awaitAllBut<2>();
        else if (later == 1u) awaitAllBut<1>();
        else awaitAllBut<0>();
    }
    /**
     * @brief Fill the ring of worker @p worker of @p workers while the grid still waits for the input row.
     * @tparam Paced One slot at a time: a full memory queue would delay the short dependent phases that run meanwhile.
     *         Never use it right before a join, which would then wait for the copies.
     */
    template <bool Paced = true, class Weights>
    __device__ __forceinline__ void preloadTeams(const Weights &weights, unsigned total, NormalizedScratch &s, unsigned worker, unsigned workers)
    {
        const unsigned first = 2u * worker + (threadIdx.x >> 7);
#pragma unroll
        for (unsigned n = 0; n < kRowSlots; ++n)
        {
            issueTeam(weights, total, s, first + n * 2u * workers, n);
            if (Paced && n + 1u < kRowSlots) awaitAllBut<0>();
        }
    }
    struct NoMilestone { __device__ __forceinline__ void operator()(unsigned) const {} };
    /**
     * @brief Project this worker's columns in order and report each milestone as soon as it is reached.
     * @param first,second,third Columns per team after which milestones 0, 1 and 2 hold. A round never runs past the next one. Scalars:
     *        an indexed local array would need a stack frame, which cooperative admission rejects.
     */
    template <unsigned Marks = 0, class Weights, class Publish, class Milestone = NoMilestone>
    __device__ __forceinline__ void projectTeams(const Weights &weights, const Publish &publish, const float *row, unsigned total,
                                                 NormalizedScratch &s, unsigned worker, unsigned workers,
                                                 unsigned first = 0, unsigned second = 0, const Milestone &milestone = {}, unsigned third = 0)
    {
        static_assert(Marks == 0 || Marks == 3);
        const auto limit = [&](unsigned m) { return m == 0u ? first : m == 1u ? second : third; };
        const unsigned t = threadIdx.x & 127u, team = threadIdx.x >> 7, step = 2u * workers;
        float2 input[16]; // chains 2t and 2t + 1
#pragma unroll
        for (unsigned k = 0; k < 16; ++k) input[k] = reinterpret_cast<const float2 *>(row)[k * 128u + t];
        // Used slots are refilled only when the ring runs low. Reading ahead further adds no bandwidth, but every other
        // request of the grid would wait behind it.
        unsigned mark = 0, issued = kRowSlots;
#pragma unroll 1
        for (unsigned base = 0;;)
        {
            while (mark < Marks && base >= limit(mark)) milestone(mark++);
            if (2u * worker + base * step >= total) break;
            unsigned end = base + NormalizedScratch::kRound;
            if (mark < Marks) end = min(end, limit(mark));
#pragma unroll 1
            for (unsigned n = base; n < end; ++n)
            {
                const unsigned index = 2u * worker + team + n * step;
                if (index >= total) break;
                awaitSlot(issued - 1u - n);
                asm volatile("bar.sync %0,128;" :: "r"(team + 1u) : "memory");
                const auto *pairs = reinterpret_cast<const unsigned *>(s.ring[team][n % kRowSlots]) + t;
                float even = 0.f, odd = 0.f;
#pragma unroll
                for (unsigned k = 0; k < 16; ++k)
                {
                    const unsigned pair = pairs[k * 128u];
                    even += input[k].x * lower(pair);
                    odd += input[k].y * upper(pair);
                }
                asm volatile("bar.sync %0,128;" :: "r"(team + 1u) : "memory");
                if (issued <= n + kAhead)
                {
                    issueTeam(weights, total, s, 2u * worker + team + issued * step, issued % kRowSlots);
                    ++issued;
                }
                *reinterpret_cast<float2 *>(&s.parts[2u * (n - base) + team][2u * t]) = make_float2(even, odd);
            }
            __syncthreads();
            const unsigned lane = threadIdx.x & 31u;
#pragma unroll 1
            for (unsigned c = threadIdx.x >> 5; c < 2u * (end - base); c += 8u)
            {
                const unsigned index = 2u * worker + (c & 1u) + (base + (c >> 1)) * step;
                if (index >= total) break;
                const float *p = s.parts[c] + lane;
                float sum = ((p[0] + p[128]) + (p[64] + p[192])) + ((p[32] + p[160]) + (p[96] + p[224]));
#pragma unroll
                for (int stride = 16; stride; stride >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, stride);
                if (!lane) publish(index, sum);
            }
            __syncthreads(); // The next round overwrites the partials.
            base = end;
        }
        while (mark < Marks) milestone(mark++);
    }

    template <class Wave>
    __device__ __forceinline__ void preloadNormalized(const Wave &wave, NormalizedScratch &s, unsigned worker, unsigned workers)
    {
        preloadTeams([&](unsigned index) { return normalizedColumn(wave, index).weights; }, wave.tiles * 8u, s, worker, workers);
    }
    template <unsigned Marks, class Wave, class Milestone>
    __device__ __forceinline__ void projectNormalized(const Wave &wave, NormalizedScratch &s, unsigned worker, unsigned workers,
                                                      unsigned first, unsigned second, unsigned third, const Milestone &milestone)
    {
        projectTeams<Marks>([&](unsigned index) { return normalizedColumn(wave, index).weights; },
                            [&](unsigned index, float sum) { if (float *out = normalizedColumn(wave, index).output) *out = sum; },
                            wave.input, wave.tiles * 8u, s, worker, workers, first, second, milestone, third);
    }

    // ---- Wo-A: 32 chains of 128 steps, one half-warp per column. Attention occupies the first blocks only; the others are carriers and
    // hold the first slots of their columns (256 weights each) before the merged heads exist.
    struct OutputRing
    {
        static constexpr unsigned kColumns = 16, kSlots = kOutputSlots;
        /** Two columns share a warp, one per half. Their 64-byte pieces alternate, so that both halves read the same 128 bytes at once. */
        unsigned char slot[kSlots][kColumns / 2u][1024];
        __device__ __forceinline__ unsigned char *at(unsigned s, unsigned column, unsigned offset)
        {
            return slot[s][column >> 1] + (offset / 64u) * 128u + (column & 1u) * 64u + offset % 64u;
        }
        float row[256]; ///< Inputs of the current step. The whole row waits in registers, sixteen values per thread: its place holds two more steps.
    };
    struct OutputShare
    {
        const char *weights = nullptr;
        const float *input = nullptr;
        float *output = nullptr;
        unsigned count = 0;
    };
    /** @return Whether @p carriers blocks can own all columns of @p groups groups, at most kColumns each. */
    __device__ __forceinline__ bool carriesOutput(unsigned carriers, unsigned groups) { return carriers / groups * (OutputRing::kColumns - 1u) >= 1024u - carriers / groups; }
    template <class Args> __device__ __forceinline__ OutputShare outputShare(const Args &a, unsigned carrier, unsigned carriers)
    {
        const unsigned per = carriers / a.groups, group = carrier / per, i = carrier % per;
        if (group >= unsigned(a.groups)) return {};
        const unsigned from = i * 1024u / per, first = group * 1024u + from;
        return {static_cast<const char *>(static_cast<const void *>(a.weight)) + std::size_t(first) * 8192u, a.input + group * 4096u,
                a.output + first, (i + 1u) * 1024u / per - from};
    }
    /** The first steps of the columns, held in registers. They are used first: every step frees eight registers for the reads of the later ones. */
    struct OutputTail
    {
        static constexpr unsigned kSteps = kOutputTail;
        unsigned pair[kSteps][8];
    };
    __device__ __forceinline__ void issueOutput(const OutputShare &share, OutputRing &ring, unsigned s, unsigned slot)
    {
        if (s < 16u)
#pragma unroll
            for (unsigned u = threadIdx.x; u < OutputRing::kColumns * 32u; u += 256u)
                if (u < share.count * 32u) copy16(ring.at(slot, u / 32u, u % 32u * 16u), share.weights + std::size_t(u / 32u) * 8192u + s * 512u + u % 32u * 16u);
        closeGroup();
    }
    __device__ __forceinline__ void preloadTail(const OutputShare &share, OutputTail &tail)
    {
        const unsigned half = threadIdx.x >> 4, l = threadIdx.x & 15u, column = half < share.count ? half : 0u;
#pragma unroll
        for (unsigned r = 0; r < OutputTail::kSteps; ++r)
        {
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) tail.pair[r][j] = issuePair(share.weights + std::size_t(column) * 8192u + r * 512u + (16u * j + l) * 4u);
            awaitPairs(tail.pair[r]);
        }
    }
    __device__ __forceinline__ void preloadOutput(const OutputShare &share, OutputRing &ring)
    {
#pragma unroll 1
        for (unsigned s = 0; s < OutputRing::kSlots; ++s)
        {
            issueOutput(share, ring, OutputTail::kSteps + s, s);
            if (s + 1u < OutputRing::kSlots) awaitAllBut<0>();
        }
    }
    __device__ __forceinline__ void projectOutput(const OutputShare &share, OutputRing &ring, const OutputTail &tail)
    {
        const unsigned half = threadIdx.x >> 4, l = threadIdx.x & 15u;
        float low = 0.f, high = 0.f;
        // The merged heads exist only now. One load per thread and 256 values; every column then reads shared memory, step by step.
        float x[16] = {};
        if (share.count)
#pragma unroll
            for (unsigned k = 0; k < 16; ++k) x[k] = share.input[threadIdx.x + 256u * k];
        const auto *input = reinterpret_cast<const float2 *>(ring.row) + l;
        const auto product = [&](unsigned pair, float2 value) {
            low = fmaf(lower(pair), value.x, low);
            high = fmaf(upper(pair), value.y, high);
        };
#pragma unroll
        for (unsigned s = 0; s < 16u; ++s)
        {
            const bool registers = s < OutputTail::kSteps;
            const unsigned order = registers ? 0u : s - OutputTail::kSteps, slot = order % OutputRing::kSlots;
            if (!registers) awaitAllBut<OutputRing::kSlots - 1u>();
            ring.row[threadIdx.x] = x[s]; // Behind the join that ends the previous step.
            __syncthreads();
            if (registers)
#pragma unroll
                for (unsigned j = 0; j < 8; ++j) product(tail.pair[registers ? s : 0u][j], input[16u * j]);
            else
            {
                const auto *pairs = reinterpret_cast<const unsigned *>(ring.at(slot, half, 0u)) + l;
#pragma unroll
                for (unsigned j = 0; j < 8; ++j) product(pairs[32u * j], input[16u * j]);
            }
            __syncthreads();
            if (!registers) issueOutput(share, ring, s + OutputRing::kSlots, slot);
        }
#pragma unroll
        for (int d = 8; d; d >>= 1)
        {
            low += __shfl_down_sync(0xffffffffu, low, d);
            high += __shfl_down_sync(0xffffffffu, high, d);
        }
        if (!l && half < share.count) share.output[half] = low + high;
    }

    // ---- query wave: K=1024, one warp per column
    template <class Wave> __device__ __forceinline__ unsigned queryColumns(const Wave &wave)
    {
        unsigned n = 0;
        for (unsigned j = 0; j < wave.count; ++j) n += wave.projections[j].columns;
        return n;
    }
    /** @return Columns of the index query. They come first: the shortlist runs while query B is still being projected. */
    template <class Wave> __device__ __forceinline__ unsigned leadingQueryColumns(const Wave &wave)
    {
        return wave.count == 2u ? static_cast<unsigned>(wave.projections[1].columns) : 0u;
    }
    template <class Wave> __device__ __forceinline__ Column queryColumn(const Wave &wave, unsigned index)
    {
        const unsigned first = leadingQueryColumns(wave);
        const bool lead = index < first;
        if (!lead) index -= first;
        const auto &p = wave.projections[lead ? 1 : 0];
        return {static_cast<const unsigned short *>(p.floatingWeights) + std::size_t(index) * 1024u, p.output + index};
    }
}
