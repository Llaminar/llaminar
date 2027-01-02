/**
 * @file CUDAServingSampler.cu
 * @brief The two kernels of the serving sampler.
 *
 * The first one gives, for each row and each 4,096 tokens, the best candidates in order and the mass of
 * all of them. The second one has a block per row. It merges candidates as far as the settings ask for
 * and draws. If the nucleus or the draw lies behind the best 256 tokens, it finds the exact token by a search
 * over the whole vocabulary: order and law are the same, only the way to the token is another.
 */
#include "kernels/cuda/serving/CUDAServingSampler.h"

#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/common/SamplingMath.h"

#include <cfloat>
#include <cstring>

namespace llaminar2::cuda::serving
{
namespace
{
namespace law = llaminar2::sampling_math;
/** Candidates of a shard without a limit from top-k. A nucleus seldom has so many; if it does, the search goes on. */
constexpr int kOpenCandidates = 64;
constexpr int kLanes = 256, kItems = kSampledTokens / kLanes, kDrawLanes = 512, kDrawWarps = kDrawLanes / 32;

/**
 * @brief Position of a token in the order "larger logit first, then smaller index", as one number.
 *
 * A better token has the larger number. Neighbouring numbers let the search below end at exactly one token.
 */
using Rank = std::uint64_t;
__device__ __forceinline__ Rank rankOf(float value, int token)
{
    std::uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffu) == 0u) bits = 0u; // Both zeros are equal.
    const std::uint32_t ordered = bits >> 31 ? ~bits : bits | 0x80000000u;
    return (static_cast<Rank>(ordered) << 32) | (0xffffffffu - static_cast<std::uint32_t>(token));
}
__device__ __forceinline__ int tokenOf(Rank rank) { return static_cast<int>(0xffffffffu - static_cast<std::uint32_t>(rank)); }

/** @brief The settings and the logits of one row. */
struct Row
{
    const float *logits;
    const std::int32_t *history;
    const std::uint32_t *repeats;
    SeatSampling s;
    int vocabulary;
    std::int32_t drafted[llaminar2::serving_step::kMaxDrafts];

    __device__ __forceinline__ bool greedy() const { return s.temperature == 0.0f || (s.top_k == 1u && s.top_p >= 1.0f); }
    /** @return Whether the best 256 tokens can decide without the mass of the others. */
    __device__ __forceinline__ bool bounded() const { return s.top_k && s.top_k <= static_cast<std::uint32_t>(kSampledCandidates); }
    __device__ __forceinline__ int candidates() const { return greedy() ? 1 : bounded() ? static_cast<int>(s.top_k) : kOpenCandidates; }
    __device__ __forceinline__ float logit(int token) const
    {
        const float value = logits[token];
        if (!s.penalized) return value;
        const std::int32_t encoded = history[token];
        int count = law::TokenPenaltyHistory::generatedCount(encoded);
        for (const std::int32_t draft : drafted) count += draft == token;
        if (!count && !(s.repetition != 1.0f && law::TokenPenaltyHistory::inPrompt(encoded))) return value;
        float additive = (count ? s.presence : 0.0f) + s.frequency * static_cast<float>(count);
        if (s.repeats) additive += __uint_as_float(repeats[token]); // Only outputs have one, so they are counted as well.
        return law::penalizedLogit(value, s.repetition, additive);
    }
    __device__ __forceinline__ float weight(float value, float best) const { return __expf((value - best) / s.temperature); }
};
__device__ __forceinline__ Row rowOf(const SamplerBinding &b, int row)
{
    const std::uint32_t seat = b.seat[row];
    Row r{b.logits + static_cast<std::size_t>(row) * b.vocabulary, b.history + static_cast<std::size_t>(seat) * b.vocabulary,
        b.repeat_penalty + static_cast<std::size_t>(seat) * b.vocabulary,
        b.settings[seat], b.vocabulary, {}};
    constexpr int kDrafts = llaminar2::serving_step::kMaxDrafts;
    for (int i = 0; i < kDrafts; ++i) r.drafted[i] = b.drafted ? b.drafted[row * kDrafts + i] : -1;
    return r;
}

/** @brief The best rank among the lanes of the block. */
template <int Warps> __device__ __forceinline__ Rank blockBest(Rank mine, Rank (&shared)[Warps])
{
    for (int mask = 16; mask; mask /= 2)
    {
        const Rank other = __shfl_xor_sync(0xffffffffu, mine, mask);
        if (other > mine) mine = other;
    }
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = mine;
    __syncthreads();
    mine = shared[0];
    for (int w = 1; w < Warps; ++w) if (shared[w] > mine) mine = shared[w];
    __syncthreads();
    return mine;
}
/** @brief Sum in an order that depends on nothing but the size of the block. */
template <int Warps> __device__ __forceinline__ float blockSum(float mine, float (&shared)[Warps])
{
    for (int mask = 16; mask; mask /= 2) mine += __shfl_xor_sync(0xffffffffu, mine, mask);
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = mine;
    __syncthreads();
    mine = 0.0f;
    for (int w = 0; w < Warps; ++w) mine += shared[w];
    __syncthreads();
    return mine;
}

__global__ __launch_bounds__(kLanes, 2) void selectCandidates(SamplerBinding b)
{
    __shared__ Rank ranks[2][kLanes / 32];
    __shared__ float sums[kLanes / 32];
    const int shard = blockIdx.x, row = blockIdx.y, first = shard * kSampledTokens;
    const Row r = rowOf(b, row);
    const std::size_t at = static_cast<std::size_t>(row * gridDim.x + shard);
    if (r.greedy() && !r.s.penalized)
    {
        Rank mine = 0u;
        float held = -FLT_MAX;
        const float *const base = r.logits + first;
        if (first + kSampledTokens <= b.vocabulary && ((reinterpret_cast<std::uintptr_t>(base) & 15u) == 0u))
        {
            const float4 *const vec = reinterpret_cast<const float4 *>(base);
#pragma unroll
            for (int i = 0; i < kItems / 4; ++i)
            {
                const int idx = i * kLanes + static_cast<int>(threadIdx.x);
                const int tok = first + idx * 4;
                const float4 v = vec[idx];
                const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int c = 0; c < 4; ++c)
                {
                    const Rank rk = rankOf(vals[c], tok + c);
                    if (rk > mine) { mine = rk; held = vals[c]; }
                }
            }
        }
        else
        {
#pragma unroll
            for (int i = 0; i < kItems; ++i)
            {
                const int tok = first + i * kLanes + static_cast<int>(threadIdx.x);
                if (tok < b.vocabulary)
                {
                    const float v = r.logits[tok];
                    const Rank rk = rankOf(v, tok);
                    if (rk > mine) { mine = rk; held = v; }
                }
            }
        }
        const Rank winner = blockBest(mine, ranks[0]);
        if (winner && winner == mine)
        {
            b.scratch.values[at * kSampledCandidates] = held;
            b.scratch.tokens[at * kSampledCandidates] = tokenOf(winner);
        }
        else if (!winner && threadIdx.x == 0)
        {
            b.scratch.values[at * kSampledCandidates] = -FLT_MAX;
            b.scratch.tokens[at * kSampledCandidates] = -1;
        }
        return;
    }
    float value[kItems];
#pragma unroll
    for (int i = 0; i < kItems; ++i)
    {
        const int token = first + i * kLanes + threadIdx.x;
        value[i] = token < b.vocabulary ? r.logit(token) : -FLT_MAX;
    }
    std::uint32_t open = 0u; // Items that are not selected yet.
#pragma unroll
    for (int i = 0; i < kItems; ++i) open |= (first + i * kLanes + static_cast<int>(threadIdx.x) < b.vocabulary ? 1u : 0u) << i;

    // Cache each thread's current best remaining item so only the single winning thread rescans on each top-K step.
    Rank myRank = 0u;
    int myItem = 0;
    float myVal = 0.0f;
#pragma unroll
    for (int i = 0; i < kItems; ++i)
    {
        const Rank rk = open >> i & 1u ? rankOf(value[i], first + i * kLanes + static_cast<int>(threadIdx.x)) : 0u;
        if (rk > myRank) { myRank = rk; myItem = i; myVal = value[i]; }
    }

    const int wanted = r.candidates();
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    float best = -FLT_MAX;
    for (int k = 0; k < wanted; ++k)
    {
        Rank warpMax = myRank;
#pragma unroll
        for (int mask = 16; mask; mask >>= 1)
        {
            const Rank other = __shfl_xor_sync(0xffffffffu, warpMax, mask);
            if (other > warpMax) warpMax = other;
        }
        Rank *const slot = ranks[k & 1];
        if (!lane) slot[warp] = warpMax;
        __syncthreads();
        Rank winner = slot[0];
#pragma unroll
        for (int w = 1; w < kLanes / 32; ++w) if (slot[w] > winner) winner = slot[w];
        const bool own = winner && winner == myRank;
        const float wonVal = myVal;
        if (own)
        {
            open &= ~(1u << myItem);
            b.scratch.values[at * kSampledCandidates + k] = wonVal;
            b.scratch.tokens[at * kSampledCandidates + k] = tokenOf(winner);
            myRank = 0u;
            myItem = 0;
            myVal = 0.0f;
#pragma unroll
            for (int i = 0; i < kItems; ++i)
            {
                const Rank rk = open >> i & 1u ? rankOf(value[i], first + i * kLanes + static_cast<int>(threadIdx.x)) : 0u;
                if (rk > myRank) { myRank = rk; myItem = i; myVal = value[i]; }
            }
        }
        else if (!winner && threadIdx.x == 0)
        {
            b.scratch.values[at * kSampledCandidates + k] = -FLT_MAX;
            b.scratch.tokens[at * kSampledCandidates + k] = -1;
        }
        if (k == 0) best = blockSum(own ? wonVal : 0.0f, sums);
    }
    if (r.greedy() || r.bounded()) return;
    float mass = 0.0f;
#pragma unroll
    for (int i = 0; i < kItems; ++i)
        if (first + i * kLanes + static_cast<int>(threadIdx.x) < b.vocabulary) mass += r.weight(value[i], best);
    mass = blockSum(mass, sums);
    if (threadIdx.x == 0) b.scratch.mass[at] = mass;
}

/** @brief Exact search over the whole vocabulary of one row, for all lanes of a block. */
struct Search
{
    const Row &r;
    float best;
    float (&sums)[kDrawWarps];

    /** @return For the token at @p rank: the mass of it and all better ones, or their number. */
    template <bool Count> __device__ __forceinline__ void upTo(const Rank (&rank)[8], float (&total)[8])
    {
        float mine[8] = {};
        for (int token = threadIdx.x; token < r.vocabulary; token += kDrawLanes)
        {
            const float value = r.logit(token), w = Count ? 1.0f : r.weight(value, best);
            const Rank own = rankOf(value, token);
#pragma unroll
            for (int p = 0; p < 8; ++p) mine[p] += own >= rank[p] ? w : 0.0f;
        }
#pragma unroll
        for (int p = 0; p < 8; ++p) total[p] = blockSum(mine[p], sums);
    }
    /**
     * @brief The first token, from the best on, at which the mass or the number reaches @p target.
     * @param reached The mass or number at that token.
     */
    template <bool Count> __device__ Rank find(float target, float &reached)
    {
        Rank low = 1u, high = ~Rank{0}; // The answer is at low or better, and worse than high.
        Rank probe[8];
        float total[8];
        for (int p = 0; p < 8; ++p) probe[p] = low;
        upTo<Count>(probe, total);
        reached = total[0];
        if (target > reached) target = reached; // Rounding only: everything is not more than the sum of everything.
        while (high - low > 1u)
        {
            const Rank span = high - low, part = span / 9u;
            for (int p = 0; p < 8; ++p)
            {
                const Rank step = part ? part * (p + 1) : static_cast<Rank>(p + 1);
                probe[p] = step < span ? low + step : high - 1u;
            }
            upTo<Count>(probe, total);
            for (int p = 0; p < 8; ++p)
            {
                if (total[p] >= target) { if (probe[p] > low) { low = probe[p]; reached = total[p]; } }
                else if (probe[p] < high) high = probe[p];
            }
        }
        return low;
    }
};

__global__ __launch_bounds__(kDrawLanes, 1) void drawToken(SamplerBinding b, int shards)
{
    __shared__ float value[kSampledCandidates], scratch[kSampledCandidates], probability[kSampledCandidates], sums[kDrawWarps];
    __shared__ int token[kSampledCandidates], kept[kSampledCandidates];
    __shared__ Rank ranks[2][kDrawWarps];
    __shared__ int found;       // The token, or -1 while it is unknown.
    const int row = blockIdx.x, lane = threadIdx.x;
    const Row r = rowOf(b, row);
    const int wanted = r.candidates();
    const std::size_t base = static_cast<std::size_t>(row) * shards;
    const float threshold = law::clamp_unit_threshold(law::mtp_spec_threshold_from_seed(r.s.seed, static_cast<int>(b.fed[row]), 0));

    // Mass of the vocabulary, for settings that need it.
    const float *lists = b.scratch.values + base * kSampledCandidates;
    const int *names = b.scratch.tokens + base * kSampledCandidates;
    Rank head = lane < shards && names[lane * kSampledCandidates] >= 0
        ? rankOf(lists[lane * kSampledCandidates], names[lane * kSampledCandidates]) : 0u;
    float head_value = lane < shards ? lists[lane * kSampledCandidates] : 0.0f;
    const Rank first = blockBest(head, ranks[0]);
    if (r.greedy())
    {
        if (lane == 0) b.sampled[row] = first ? tokenOf(first) : -1;
        return;
    }
    const float best = blockSum(head == first && head ? head_value : 0.0f, sums);
    const bool whole = !r.greedy() && !r.bounded();
    const float all = whole ? blockSum(lane < shards ? b.scratch.mass[base + lane] * r.weight(lists[lane * kSampledCandidates], best) : 0.0f, sums) : 0.0f;

    // Merge the lists of the shards, best token first. Each lane stands on the next candidate of its shard.
    const bool nucleus = r.s.top_p > 0.0f && r.s.top_p < 1.0f, limited = whole && r.s.top_k != 0u && r.s.top_k < static_cast<std::uint32_t>(b.vocabulary);
    const int last = whole ? kSampledCandidates : wanted;
    int next = 0, merged = 0;
    float cumulative = 0.0f;
    // Without a limit on the number, the merge ends as soon as nucleus and draw are certain.
    const float enough = nucleus ? r.s.top_p * all : threshold * all;
    const int warpLane = lane & 31, warpId = lane >> 5;
    for (; merged < last; ++merged)
    {
        Rank warpMax = head;
#pragma unroll
        for (int mask = 16; mask; mask >>= 1)
        {
            const Rank other = __shfl_xor_sync(0xffffffffu, warpMax, mask);
            if (other > warpMax) warpMax = other;
        }
        Rank *const slot = ranks[merged & 1];
        if (!warpLane) slot[warpId] = warpMax;
        __syncthreads();
        Rank winner = slot[0];
#pragma unroll
        for (int w = 1; w < kDrawWarps; ++w) if (slot[w] > winner) winner = slot[w];
        if (!winner) break;
        const bool own = winner == head;
        bool ends = false; // The list of this shard ends, but the shard may have more tokens.
        if (own)
        {
            value[merged] = head_value;
            token[merged] = tokenOf(winner);
            ++next;
            const bool more = next < wanted && names[lane * kSampledCandidates + next] >= 0;
            head = more ? rankOf(lists[lane * kSampledCandidates + next], names[lane * kSampledCandidates + next]) : 0u;
            head_value = more ? lists[lane * kSampledCandidates + next] : 0.0f;
            ends = whole && next == wanted;
        }
        const bool unknown = __syncthreads_or(own && ends) != 0; // Which token comes next.
        if (whole && !limited)
        {
            cumulative += r.weight(value[merged], best);
            if (cumulative >= enough) { ++merged; break; }
        }
        if (unknown) { ++merged; break; }
    }
    __syncthreads();

    if (lane == 0)
    {
        found = -1;
        if (r.greedy()) found = token[0];
        else if (r.bounded())
        {
            // The arithmetic of the host sampler, on the same sorted list.
            law::build_topk_topp_distribution_from_sorted(value, token, merged, r.s.top_p, r.s.temperature, kept, probability, scratch);
            found = law::sample_distribution_with_threshold(kept, probability, merged, threshold);
            if (found < 0) found = token[0];
        }
        else if (!limited && cumulative >= enough)
        {
            // The nucleus ends inside the list; or there is none and the draw does.
            const float mass = nucleus ? threshold * cumulative : enough;
            float sum = 0.0f;
            for (int i = 0; i < merged && found < 0; ++i)
            {
                sum += r.weight(value[i], best);
                if (sum >= mass) found = token[i];
            }
        }
    }
    __syncthreads();
    if (found < 0)
    {
        Search search{r, best, sums};
        float mass = all, reached;
        if (limited)
        {
            const Rank last = search.template find<true>(static_cast<float>(r.s.top_k), reached);
            const Rank at[8]{last, last, last, last, last, last, last, last};
            float total[8];
            search.template upTo<false>(at, total);
            mass = total[0];
        }
        if (nucleus) (void)search.template find<false>(r.s.top_p * mass, mass);
        const Rank drawn = search.template find<false>(threshold * mass, reached);
        if (lane == 0) found = tokenOf(drawn);
        __syncthreads();
    }
    if (lane == 0) b.sampled[row] = found;
}
__global__ void copyCompactArgmaxKernel(const float *pairs, std::int32_t *sampled)
{
    sampled[0] = __float_as_int(pairs[1]);
}
#if CUDART_VERSION >= 13000
/** @brief Size both sampler launches to the live row count of a counted decode body (zero idle blocks). */
__global__ void sizeCountedSamplerKernel(cudaGraphDeviceNode_t select_node, cudaGraphDeviceNode_t draw_node,
    const serving_step::Window *window, int shards, int max_rows)
{
    const std::uint32_t live = window->rows;
    if (!live || live > static_cast<std::uint32_t>(max_rows)) __trap();
    cudaError_t status = cudaGraphKernelNodeSetEnabled(select_node, true);
    if (status == cudaSuccess) status = cudaGraphKernelNodeSetGridDim(select_node, dim3(static_cast<unsigned>(shards), live));
    if (status == cudaSuccess) status = cudaGraphKernelNodeSetEnabled(draw_node, true);
    if (status == cudaSuccess) status = cudaGraphKernelNodeSetGridDim(draw_node, dim3(live));
    if (status != cudaSuccess) __trap();
}
#endif
} // namespace

cudaError_t recordSampler(const SamplerBinding &binding, int rows, cudaStream_t stream)
{
    const int shards = sampledShards(binding.vocabulary);
    if (!stream || rows <= 0 || binding.vocabulary <= 0 || shards > kDrawLanes) return cudaErrorInvalidValue;
    selectCandidates<<<dim3(shards, rows), kLanes, 0, stream>>>(binding);
    drawToken<<<rows, kDrawLanes, 0, stream>>>(binding, shards);
    return cudaGetLastError();
}

cudaError_t recordCountedSampler(const SamplerBinding &binding, const serving_step::Window *window, int max_rows, cudaStream_t stream)
{
#if CUDART_VERSION < 13000
    (void)binding; (void)window; (void)max_rows; (void)stream;
    return cudaErrorNotSupported;
#else
    const int shards = sampledShards(binding.vocabulary);
    if (!stream || !window || max_rows <= 0 || binding.vocabulary <= 0 || shards > kDrawLanes) return cudaErrorInvalidValue;
    SamplerBinding b = binding;
    int s = shards, cap = max_rows;
    const serving_step::Window *w = window;
    cudaGraphDeviceNode_t select_handle = 0, draw_handle = 0;
    void *select_args[]{&b};
    void *draw_args[]{&b, &s};
    void *control_args[]{&select_handle, &draw_handle, &w, &s, &cap};
    CUDACapturedKernelWork work[2]{};
    work[0].params.func = reinterpret_cast<void *>(selectCandidates);
    work[0].params.gridDim = dim3(static_cast<unsigned>(shards), 1u);
    work[0].params.blockDim = dim3(kLanes);
    work[0].params.kernelParams = select_args;
    work[1].params.func = reinterpret_cast<void *>(drawToken);
    work[1].params.gridDim = dim3(1u);
    work[1].params.blockDim = dim3(kDrawLanes);
    work[1].params.kernelParams = draw_args;
    cudaKernelNodeParams control{};
    control.func = reinterpret_cast<void *>(sizeCountedSamplerKernel);
    control.gridDim = control.blockDim = dim3(1u);
    control.kernelParams = control_args;
    return appendCUDADeferredKernelChain(stream, control, 5u, work);
#endif
}

cudaError_t recordCompactArgmax(const float *pairs, std::int32_t *sampled, cudaStream_t stream)
{
    if (!stream || !pairs || !sampled) return cudaErrorInvalidValue;
    copyCompactArgmaxKernel<<<1, 1, 0, stream>>>(pairs, sampled);
    return cudaGetLastError();
}
} // namespace llaminar2::cuda::serving
