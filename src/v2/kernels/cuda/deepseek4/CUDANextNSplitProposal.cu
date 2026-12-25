/**
 * @file CUDANextNSplitProposal.cu
 * @brief One cooperative kernel per NextN step: own token ranges of the head, winner of all cards, softmax masses, proposal.
 */
#include <cuda_fp16.h> // First: the embedding decoder behind the next header needs its types.
#include "CUDANextNSplitProposal.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/cuda/ops/CUDAInlineRankSum.cuh"
#include "kernels/cuda/ops/CUDASamplingCommon.cuh"

#include <cooperative_groups.h>
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace llaminar2::deepseek4
{
namespace
{
    namespace inlined = ::llaminar2::cuda::inline_rank_sum;
    using Boundary = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;
    using Program = CUDANextNSplitProposalProgram;
    constexpr unsigned kThreads = 256, kWarps = kThreads / 32, kResidents = 3, kColumnsPerWarp = 2;

    struct Args
    {
        CUDANextNSplitProposalBinding b;
        int firstRange, endRange; ///< Own partial ranges.
    };
    struct Scratch
    {
        alignas(8) float held[Program::kMaxWidth];
        float slots[kThreads];
        float warpValues[kWarps];
        int warpIds[kWarps];
    };

    __device__ __forceinline__ unsigned loadPair(const std::uint16_t *weights)
    {
        unsigned pair;
        asm volatile("ld.global.u32 %0,[%1];" : "=r"(pair) : "l"(weights)); // Issue now, not at the first use.
        return pair;
    }

    /**
     * @brief Logits of the own columns, with the chains and folds of floating_tiny_block_m1_streaming_projection_kernel, which projects a whole row.
     * @return The best column of this thread: lowest identifier among equal logits.
     */
    __device__ __forceinline__ CudaArgmaxPair project(const CUDANextNSplitProposalBinding &b, int first, int end, Scratch &s)
    {
        CudaArgmaxPair best{-FLT_MAX, INT_MAX};
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int col = first + int(blockIdx.x * kWarps + warp) * int(kColumnsPerWarp); col < end; col += int(gridDim.x * kWarps * kColumnsPerWarp))
        {
            const std::uint16_t *weights[2] = {b.weights + std::size_t(col) * b.width + 2 * lane,
                                               b.weights + std::size_t(col + 1 < end ? col + 1 : col) * b.width + 2 * lane};
            float chain[2][4][2] = {};
#pragma unroll 1
            for (int base = 0; base < b.width; base += 512)
            {
                unsigned pair[2][8];
#pragma unroll
                for (int j = 0; j < 8; ++j)
#pragma unroll
                    for (int n = 0; n < 2; ++n) pair[n][j] = loadPair(weights[n] + base + 64 * j);
#pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    const float2 x = *reinterpret_cast<const float2 *>(s.held + base + 64 * j + 2 * lane);
#pragma unroll
                    for (int n = 0; n < 2; ++n)
                    {
                        chain[n][j & 3][0] += x.x * __uint_as_float(pair[n][j] << 16);
                        chain[n][j & 3][1] += x.y * __uint_as_float(pair[n][j] & 0xffff0000u);
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < 2; ++n)
            {
                float low = (chain[n][0][0] + chain[n][2][0]) + (chain[n][1][0] + chain[n][3][0]);
                float high = (chain[n][0][1] + chain[n][2][1]) + (chain[n][1][1] + chain[n][3][1]);
#pragma unroll
                for (int stride = 16; stride > 0; stride >>= 1)
                {
                    low += __shfl_down_sync(0xffffffffu, low, stride);
                    high += __shfl_down_sync(0xffffffffu, high, stride);
                }
                if (lane == 0 && col + n < end)
                {
                    const float value = low + high;
                    b.logits[col + n] = value;
                    if (argmax_better(value, col + n, best.value, best.index)) best = {value, col + n};
                }
            }
        }
        return best;
    }

    __global__ __launch_bounds__(kThreads, kResidents) void nextNSplitProposalKernel(const __grid_constant__ Args a)
    {
        __shared__ Scratch s;
        const auto grid = cooperative_groups::this_grid();
        const auto &b = a.b;
        const auto &p = b.proposal;
        const unsigned t = threadIdx.x;
        constexpr int columns = CUDANextNProposal::kColumnsPerPartial;
        const int end = min(p.vocab, a.endRange * columns);
#pragma unroll 8
        for (int k = t; k < b.width; k += kThreads) s.held[k] = b.hidden[k];
        __syncthreads();
        const auto own = cuda_argmax_block_reduce(project(b, a.firstRange * columns, end, s), s.warpValues, s.warpIds);
        if (!t)
        {
            b.blockValues[blockIdx.x] = own.value;
            b.blockIds[blockIdx.x] = own.index;
        }
        grid.sync();
        if (!blockIdx.x)
        {
            CudaArgmaxPair best{-FLT_MAX, INT_MAX};
            for (unsigned i = t; i < gridDim.x; i += kThreads)
                if (argmax_better(b.blockValues[i], b.blockIds[i], best.value, best.index)) best = {b.blockValues[i], b.blockIds[i]};
            best = cuda_argmax_block_reduce(best, s.warpValues, s.warpIds);
            // Column 2r holds the best logit of participant r, column 2r + 1 its token: an exact float. Everybody else adds zero.
            if (!t)
            {
                s.slots[0] = best.value;
                s.slots[1] = static_cast<float>(best.index);
            }
            __syncthreads();
            const unsigned words = 2u * b.peer.layout.participants;
            if (t < words)
            {
                const float mine = t / 2u == unsigned(b.peer.rank) ? s.slots[t & 1u] : 0.f;
                const unsigned epoch = inlined::epochOf(b.peer, t);
                inlined::send(b.peer, t, mine, epoch);
                const float all = inlined::receive(b.peer, t, mine, epoch);
                s.held[t] = all; // The held row is used up.
            }
            __syncthreads();
            if (!t)
            {
                best = {-FLT_MAX, INT_MAX};
                for (unsigned r = 0; r < unsigned(b.peer.layout.participants); ++r)
                    if (argmax_better(s.held[2u * r], static_cast<int>(s.held[2u * r + 1u]), best.value, best.index))
                        best = {s.held[2u * r], static_cast<int>(s.held[2u * r + 1u])};
                if (best.index < 0 || best.index >= p.vocab || !isfinite(best.value)) __trap();
                *b.winner = best.index;
                *b.winnerLogit = best.value;
            }
            inlined::retire(b.peer, words);
        }
        grid.sync();
        // ---- softmax mass of the other tokens relative to the winner, in the order of nextNPartialMassKernel()
        const int ranges = (p.vocab + columns - 1) / columns, winner = *b.winner;
        const float top = *b.winnerLogit;
        for (int range = a.firstRange + int(blockIdx.x); range < a.endRange; range += gridDim.x)
        {
            const int stop = min(p.vocab, (range + 1) * columns);
            float sum = 0.f;
            for (int c = range * columns + int(t); c < stop; c += kThreads)
                if (c != winner) sum = __fadd_rn(sum, expf(b.logits[c] - top));
            s.slots[t] = sum;
            __syncthreads();
            if (!t)
            {
                sum = 0.f;
                for (unsigned i = 0; i < kThreads; ++i) sum = __fadd_rn(sum, s.slots[i]);
                p.partials[range] = sum;
            }
            __syncthreads();
        }
        grid.sync();
        if (blockIdx.x) return;
        if (int(t) < ranges)
        {
            const bool mine = int(t) >= a.firstRange && int(t) < a.endRange;
            const float value = mine ? p.partials[t] : 0.f;
            const unsigned epoch = inlined::epochOf(b.peer, t);
            inlined::send(b.peer, t, value, epoch);
            const float all = inlined::receive(b.peer, t, value, epoch);
            s.slots[t] = all;
            if (!mine) p.partials[t] = all;
        }
        __syncthreads();
        inlined::retire(b.peer, ranges);
        if (t) return;
        double others = 0.0;
        for (int i = 0; i < ranges; ++i) others += s.slots[i];
        p.confidence[p.step] = static_cast<float>(-log(max(others, 1e-12)));
        p.support[static_cast<std::size_t>(p.step) * p.supportStride] = winner;
        p.probability[static_cast<std::size_t>(p.step) * p.supportStride] = 1.f;
        p.proposals[p.step] = winner;
    }
}

struct CUDANextNSplitProposalProgram::Impl
{
    Args args;
    NativeCooperativeKernelAdmission native;
    unsigned blocks;
};

CUDANextNSplitProposalProgram::CUDANextNSplitProposalProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}

CUDANextNSplitProposalProgram CUDANextNSplitProposalProgram::prepare(DeviceId device, const CUDANextNSplitProposalBinding &b, std::uint64_t generation)
{
    const auto &p = b.proposal;
    const int members = b.peer.layout.participants, ranges = p.partialCount();
    if (!device.is_cuda() || members < 2 || b.peer.rank < 0 || b.peer.rank >= members || !b.peer.endpoints || !b.peer.abort || !admits(p.vocab, b.width, members) ||
        b.peer.layout.bank_elements / 2u < static_cast<std::size_t>(std::max(ranges, 2 * members)) || 2 * members > int(kThreads) || p.step < 0 || p.supportStride <= 0 ||
        !b.hidden || !b.weights || reinterpret_cast<std::uintptr_t>(b.weights) % 4u || !b.logits || p.logits != b.logits || !b.winner || p.winner != b.winner ||
        !b.winnerLogit || p.winnerLogit != b.winnerLogit || !p.partials || !p.support || !p.proposals || !p.probability || !p.confidence || !b.blockValues || !b.blockIds)
        throw std::invalid_argument("DeepSeek-V4 split NextN proposal has incomplete operands or a head that it does not admit");
    const Args args{b, firstRange(ranges, b.peer.rank, members), firstRange(ranges, b.peer.rank + 1, members)};
    const auto native = Boundary::prepare(device, reinterpret_cast<const void *>(nextNSplitProposalKernel), kThreads, 0u, generation);
    const auto own = static_cast<std::size_t>(std::min(p.vocab, args.endRange * CUDANextNProposal::kColumnsPerPartial) - args.firstRange * CUDANextNProposal::kColumnsPerPartial);
    const auto rounds = (own + kWarps * kColumnsPerWarp - 1u) / (kWarps * kColumnsPerWarp);
    const auto blocks = static_cast<unsigned>(std::min({kMaxBlocks, static_cast<std::size_t>(native.maximumGrid()), rounds}));
    if (!blocks) throw std::invalid_argument("DeepSeek-V4 split NextN proposal has no resident grid");
    return CUDANextNSplitProposalProgram(std::make_shared<const Impl>(Impl{args, native, blocks}));
}

void CUDANextNSplitProposalProgram::record(void *stream, std::uint64_t generation) const
{
    auto args = impl_->args;
    void *parameters[]{&args};
    Boundary::launch(impl_->native, parameters, impl_->blocks, stream, generation);
}
} // namespace llaminar2::deepseek4
