/**
 * @file CUDANextNSplitProposal.cu
 * @brief One cooperative kernel per NextN step: own token ranges of the head, winner of all cards, softmax masses, proposal.
 */
#include <cuda_fp16.h> // First: the embedding decoder behind the next header needs its types.
#include "CUDANextNSplitProposal.h"
#include "CUDADeepSeekV4DraftHead.cuh"
#include "CUDADeepSeekV4SplitVocabulary.cuh"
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
    constexpr unsigned kThreads = 256, kWarps = kThreads / 32, kResidents = 2;

    struct Args
    {
        CUDANextNSplitProposalBinding b;
        int firstRange, endRange; ///< Own partial ranges.
    };
    struct Scratch
    {
        draft_head::Row row;
        float slots[kThreads];
        float warpValues[kWarps];
        int warpIds[kWarps];
    };

    /** @brief Logits of the own columns. @return The best column of this thread: lowest identifier among equal logits. */
    __device__ __forceinline__ CudaArgmaxPair projectOwn(const CUDANextNSplitProposalBinding &b, Scratch &s)
    {
        CudaArgmaxPair best{-FLT_MAX, INT_MAX};
        const int step = static_cast<int>(gridDim.x) * int(kWarps);
        int column = static_cast<int>(blockIdx.x) * int(kWarps) + static_cast<int>(threadIdx.x >> 5);
        draft_head::Column arriving;
        draft_head::request(b.head, column, arriving);
#pragma unroll 1
        for (; column < b.head.columns; column += step)
        {
            const draft_head::Column now = arriving;
            draft_head::request(b.head, column + step, arriving); // The next column travels during the products of this one.
            const float value = draft_head::project(s.row, now, b.head.width);
            if (threadIdx.x & 31u) continue;
            const int token = b.head.first + column;
            b.logits[token] = value;
            if (argmax_better(value, token, best.value, best.index)) best = {value, token};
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
        draft_head::round(b.hidden, b.head.width, s.row);
        const auto own = cuda_argmax_block_reduce(projectOwn(b, s), s.warpValues, s.warpIds);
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
            best = bestOfParticipants(b.peer, best, s.slots);
            if (!t)
            {
                if (best.index < 0 || best.index >= p.vocab || !isfinite(best.value)) __trap();
                *b.winner = best.index;
                *b.winnerLogit = best.value;
            }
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
    if (!device.is_cuda() || members < 2 || b.peer.rank < 0 || b.peer.rank >= members || !b.peer.endpoints || !b.peer.abort || !admits(p.vocab, b.head.width, members) ||
        b.peer.layout.bank_elements / 2u < static_cast<std::size_t>(std::max(ranges, 2 * members)) || 2 * members > int(kThreads) || p.step < 0 || p.supportStride <= 0 ||
        !b.hidden || !b.head.codes || !b.head.scales || reinterpret_cast<std::uintptr_t>(b.head.codes) % 16u || !b.logits || p.logits != b.logits || !b.winner || p.winner != b.winner ||
        !b.winnerLogit || p.winnerLogit != b.winnerLogit || !p.partials || !p.support || !p.proposals || !p.probability || !p.confidence || !b.blockValues || !b.blockIds)
        throw std::invalid_argument("DeepSeek-V4 split NextN proposal has incomplete operands or a head that it does not admit");
    const Args args{b, firstRange(ranges, b.peer.rank, members), firstRange(ranges, b.peer.rank + 1, members)};
    const auto native = Boundary::prepare(device, reinterpret_cast<const void *>(nextNSplitProposalKernel), kThreads, 0u, generation);
    const auto [first, columns] = ownColumns(p.vocab, b.peer.rank, members);
    if (b.head.first != first || b.head.columns != columns) throw std::invalid_argument("DeepSeek-V4 split NextN proposal has the head columns of another participant");
    const auto rounds = (static_cast<std::size_t>(columns) + kWarps - 1u) / kWarps;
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
