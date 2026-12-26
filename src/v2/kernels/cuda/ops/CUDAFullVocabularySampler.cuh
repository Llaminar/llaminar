/** @file CUDAFullVocabularySampler.cuh
 * @brief One draw, or one accept-or-correct decision, from the law of a complete vocabulary row: temperature and nucleus without a top-k limit.
 *
 * The compact samplers keep at most 256 candidates, so a request without top-k has no table there. Here one block evaluates the whole row in place.
 * Every candidate has an integer weight, rint(2^44 exp((z - max) / T)), as in DistributedStochasticSamplerDevice.inl. Integer sums do not depend on their
 * order, so the token does not depend on the grid. 2^19 candidates fit into 63 bits.
 *
 * The nucleus is the shortest prefix in the order (logit descending, identifier ascending) whose mass reaches top_p. Its cutoff logit is found by a
 * sixteen-way search over the ordered bits of the logits, which leaves the vocabulary for a short list as soon as one suffices; of the candidates at the cutoff, those with the lowest identifiers belong to it.
 */
#pragma once
#include "kernels/common/DistributedStochasticSamplerDevice.inl"

namespace llaminar2::full_vocabulary
{
    using namespace dist_sampling_dev;
    constexpr unsigned kThreads = 256;
    constexpr int kMaxVocabulary = 1 << 19;
    constexpr int kListed = 11; ///< Candidates per thread that the cutoff search keeps in shared memory. More would exceed the 48 KiB of a static allocation.

    /** @brief A row and its law. The history is read while loading; the logits stay as they are. */
    struct Law
    {
        const float *logits;
        int vocab, row; ///< @ref row is the row of the penalty history, not an offset into @ref logits.
        float temperature, topP;
        sampling_math::PenaltyLogitRead history;
    };
    /** @brief Uniform draws in [0, 1). Without a proposal only @ref sample is used. */
    struct Draws { float accept, sample; };
    /** @brief Token -1: the row has no finite logit. */
    struct Verdict { int token; bool accepted; double probability; };
    struct Scratch
    {
        std::uint64_t mass[kThreads], bins[16];
        std::uint64_t own[16][kThreads]; ///< Every thread has its own bins: atomic sums of 64 bits in shared memory made the search five times slower.
        std::uint32_t low[kThreads], high[kThreads], pivots[16];
        std::uint32_t list[kListed][kThreads]; ///< Ordered logits inside the search range.
        std::uint32_t searchLow, searchHigh, before;
        std::uint64_t target, above, base, quota; ///< above: mass of the candidates over the search range.
        int overflow, part, token, accepted;
        double probability;
    };

    /** @brief Reduce s.mass by sum, s.low by minimum and s.high by maximum into their first elements. */
    __device__ __forceinline__ void reduce(Scratch &s)
    {
        const unsigned t = threadIdx.x;
        __syncthreads();
        for (unsigned half = kThreads / 2; half; half /= 2)
        {
            if (t < half)
            {
                s.mass[t] += s.mass[t + half];
                s.low[t] = min(s.low[t], s.low[t + half]);
                s.high[t] = max(s.high[t], s.high[t + half]);
            }
            __syncthreads();
        }
    }

    /**
     * @brief Decide one row with all threads of a block.
     * @param proposal Token to verify, or -1 for a plain draw. It is accepted with its probability p. Otherwise the token comes from the law without it, which
     *        is the residual law of a draft that proposes this token with certainty.
     * @return The verdict, in thread zero.
     */
    template <bool WithHistory>
    __device__ __forceinline__ Verdict decide(const Law &law, int proposal, Draws draws, Scratch &s)
    {
        const int t = static_cast<int>(threadIdx.x), n = law.vocab;
        const double inverse = 1. / static_cast<double>(law.temperature);
        const auto read = [&](int c, float &z) {
            z = sampling_math::historyLogit<WithHistory>(law.logits[c], c, law.row, law.history);
            return isfinite(z);
        };
        // Largest logit.
        float z, own = -FLT_MAX;
        bool any = false;
        for (int c = t; c < n; c += int(kThreads))
            if (read(c, z)) { own = fmaxf(own, z); any = true; }
        s.high[t] = any ? fp32ToOrderedKey(own) : 0u;
        s.low[t] = ~0u;
        s.mass[t] = any;
        reduce(s);
        const bool finite = s.mass[0] != 0u;
        const float peak = orderedKeyToFp32(s.high[0]);
        const std::uint32_t top = s.high[0];
        __syncthreads();
        if (!finite) return {-1, false, 0.};
        const double shift = static_cast<double>(peak) * inverse;
        const auto weight = [&](float value) { return quantizeNormalizedExpWeight(exp(static_cast<double>(value) * inverse - shift)); };

        std::uint32_t cutoff = 0u;     // Candidates above it belong to the law, and at it the first `quota` of them.
        const bool nucleus = law.topP < 1.f;
        if (nucleus)
        {
            // A weight below 2^-45 of the largest one is zero, so nothing lower than 32 temperatures under the peak matters.
            const auto below = [&](int bin) { return fp32ToOrderedKey(fmaxf(peak - 2.f * float(16 - bin) * law.temperature, -FLT_MAX)); };
            if (!t)
            {
                s.searchLow = below(0);
                s.searchHigh = top;
                s.above = 0u;
                s.overflow = 0;
            }
            __syncthreads();
            int listed = -1; // Candidates of this thread in s.list, once those of the whole range fit there.
            for (int round = 0; s.searchLow < s.searchHigh || !round; ++round)
            {
                const std::uint32_t first = s.searchLow, last = s.searchHigh;
                const std::uint64_t span = std::uint64_t(last) - first + 1u;
                const int bins = round && span < 16u ? int(span) : 16;
                __syncthreads();
#pragma unroll
                for (int b = 0; b < 16; ++b) s.own[b][t] = 0u;
                if (t < 16) s.pivots[t] = !round ? below(t) : first + std::uint32_t(span < 16u ? t : (std::uint64_t(t) * span) / 16u);
                __syncthreads();
                const auto add = [&](std::uint32_t key) {
                    int b = 0; // Last pivot at or below the key.
                    for (int step = 8; step; step /= 2)
                        if (b + step < bins && s.pivots[b + step] <= key) b += step;
                    s.own[b][t] += weight(orderedKeyToFp32(key));
                };
                if (listed >= 0)
                {
                    for (int i = 0; i < listed; ++i)
                        if (const std::uint32_t key = s.list[i][t]; key >= first && key <= last) add(key);
                }
                else
                {
                    int found = 0;
                    for (int c = t; c < n; c += int(kThreads))
                    {
                        if (!read(c, z)) continue;
                        const std::uint32_t key = fp32ToOrderedKey(z);
                        if (key < first || key > last) continue;
                        add(key);
                        if (found < kListed) s.list[found][t] = key;
                        ++found;
                    }
                    if (found > kListed) s.overflow = 1;
                    __syncthreads();
                    if (!s.overflow) listed = found;
                    __syncthreads();
                    if (!t) s.overflow = 0;
                }
                __syncthreads();
                {
                    // Sixteen threads per bin, then one of them.
                    const int b = t & 15, lane = t >> 4;
                    std::uint64_t sum = 0u;
#pragma unroll
                    for (int i = 0; i < 16; ++i) sum += s.own[b][lane * 16 + i];
                    __syncthreads();
                    s.own[b][lane] = sum;
                    __syncthreads();
                    if (t < 16)
                    {
                        std::uint64_t all = 0u;
#pragma unroll
                        for (int i = 0; i < 16; ++i) all += s.own[t][i];
                        s.bins[t] = all;
                    }
                    __syncthreads();
                }
                if (!t)
                {
                    if (!round)
                    {
                        std::uint64_t total = 0u;
                        for (int b = 0; b < 16; ++b) total += s.bins[b];
                        s.target = computeNucleusTarget(u128From64(total), law.topP).lo;
                    }
                    int b = bins - 1;
                    for (; b && s.above + s.bins[b] < s.target; --b) s.above += s.bins[b];
                    s.searchLow = s.pivots[b];
                    if (b + 1 < bins) s.searchHigh = s.pivots[b + 1] - 1u;
                }
                __syncthreads();
            }
            cutoff = s.searchLow;
        }

        // Each thread owns a run of neighbouring identifiers, so a prefix over the threads is one over the identifiers.
        const int run = (n + int(kThreads) - 1) / int(kThreads);
        std::uint64_t mass = 0u;
        std::uint32_t ties = 0u, before = 0u;
        for (int c = t * run, end = min(n, c + run); c < end; ++c)
        {
            if (!read(c, z)) continue;
            const std::uint32_t key = fp32ToOrderedKey(z);
            if (nucleus && key <= cutoff)
            {
                ties += key == cutoff;
                before += key == cutoff && c < proposal;
            }
            else mass += weight(z);
        }
        s.mass[t] = mass;
        s.low[t] = ties;
        s.high[t] = before;
        __syncthreads();
        const std::uint64_t tie = nucleus ? weight(orderedKeyToFp32(cutoff)) : 0u;
        if (!t)
        {
            std::uint64_t strict = 0u, all = 0u, earlier = 0u;
            for (unsigned i = 0; i < kThreads; ++i) { strict += s.mass[i]; all += s.low[i]; earlier += s.high[i]; }
            std::uint64_t quota = 0u;
            if (nucleus && s.target > strict) quota = computeTieQuota(u128From64(s.target - strict), tie, all);
            if (nucleus && !strict && !quota) quota = 1u;
            const std::uint64_t kept = strict + quota * tie;
            std::uint64_t excluded = 0u;
            s.token = -1;
            s.accepted = 0;
            if (proposal >= 0 && proposal < n && read(proposal, z))
            {
                const std::uint32_t key = fp32ToOrderedKey(z);
                if (!nucleus || key > cutoff) excluded = weight(z);
                else if (key == cutoff && earlier < quota) excluded = tie;
            }
            s.probability = double(excluded) / double(kept);
            if (excluded && computeCdfTarget(u128From64(kept), draws.accept).lo < excluded)
            {
                s.token = proposal;
                s.accepted = 1;
            }
            else
            {
                // Without the proposal. Something remains: a law of one token always accepts it.
                std::uint64_t rest = computeCdfTarget(u128From64(kept - excluded), draws.sample).lo, left = quota;
                const int home = excluded ? proposal / run : -1;
                for (int i = 0; i < int(kThreads); ++i)
                {
                    const std::uint64_t take = left < s.low[i] ? left : s.low[i];
                    const std::uint64_t own = s.mass[i] + take * tie - (i == home ? excluded : 0u);
                    s.part = i;
                    s.quota = left;
                    s.base = rest;
                    if (rest < own) break;
                    rest -= own;
                    left -= take;
                }
                s.token = -2; // Search the run.
            }
            s.before = excluded ? 1u : 0u;
        }
        __syncthreads();
        if (s.token == -2)
        {
            const int first = s.part * run, end = min(n, first + run);
            const bool without = s.before;
            __syncthreads();
            for (int base = first; base < end; base += int(kThreads))
            {
                const int c = base + t;
                std::uint64_t w = 0u;
                bool atCutoff = false;
                if (c < end && read(c, z) && !(without && c == proposal))
                {
                    const std::uint32_t key = fp32ToOrderedKey(z);
                    atCutoff = nucleus && key == cutoff;
                    if (!nucleus || key >= cutoff) w = weight(z);
                }
                else if (c < end && c == proposal && nucleus && isfinite(z)) atCutoff = fp32ToOrderedKey(z) == cutoff; // It uses up its place at the cutoff.
                s.mass[t] = w;
                s.low[t] = atCutoff;
                __syncthreads();
                if (!t)
                    for (int i = 0; i < int(kThreads) && s.token == -2 && base + i < end; ++i)
                    {
                        std::uint64_t w = s.mass[i];
                        if (s.low[i])
                        {
                            if (!s.quota) w = 0u;
                            else --s.quota;
                        }
                        if (s.base < w) s.token = base + i;
                        else s.base -= w;
                    }
                __syncthreads();
                const bool found = s.token != -2;
                __syncthreads();
                if (found) break;
            }
        }
        return {s.token, s.accepted != 0, s.probability};
    }
}
