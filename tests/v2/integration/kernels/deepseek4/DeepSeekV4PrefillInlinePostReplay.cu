/**
 * @file DeepSeekV4PrefillInlinePostReplay.cu
 * @brief Exercise production router arithmetic in a three-CTA retained graph.
 *
 * Raw logits are copied only for this test: the production scoring consumer
 * masks that bank in place. No producer-side observation is added to the engine.
 */
#include "DeepSeekV4PrefillInlinePostReplay.h"
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillRouterTile.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PostAttentionRouting.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillInlineDense.cuh"
#define DSV4_CUDA 1
// Include the shared-expert leaf without instantiating the unrelated
// standalone kernel catalogue in this replay translation unit.
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillSharedExpert.cuh"

namespace llaminar2::test
{
namespace
{
    namespace post = deepseek4::cuda::post_attention;
    namespace dense = post::inline_dense;
    namespace original = deepseek4::cuda::prefill_router;
    // The replay exercises 81 experts, including an incomplete router tile.
    // Size its scorer to that fixture rather than the production 1024-expert cap.
    constexpr int Top = 6, MaxExperts = 128;
    constexpr unsigned Resident = 3;
#if CUDART_VERSION >= 13000
    template<bool SingleTerm>
    __device__ unsigned blocks(const InlinePostReplay &b, unsigned rows)
    {
        return min(Resident, SingleTerm ? dense::tasks(rows, b.experts) :
            dense::ceilTiles(rows, 8u) * dense::ceilTiles(b.experts, 8u));
    }

    template<bool SingleTerm>
    __global__ void selectReplay(cudaGraphDeviceNode_t handle, InlinePostReplay b)
    {
        const auto rows = *b.live;
        if (rows > b.capacity) __trap();
        const auto count = blocks<SingleTerm>(b, rows);
        if ((count && cudaGraphKernelNodeSetGridDim(handle, dim3(count)) != cudaSuccess) ||
            cudaGraphKernelNodeSetEnabled(handle, count != 0u) != cudaSuccess) __trap();
    }

    // The retained test has a fixed grid of at most three CTAs, so it does
    // not need a launch-bound register constraint beyond its explicit block size.
    template<bool SingleTerm>
    __global__ void replay(const __grid_constant__ InlinePostReplay b)
    {
        const auto rows = *b.live;
        if (!rows || rows > b.capacity || gridDim.x != blocks<SingleTerm>(b, rows)) __trap();
        if (threadIdx.x == 0u && blockIdx.x == 0u) *b.issued = gridDim.x;
        const auto grid = cooperative_groups::this_grid();
        __shared__ union {
            dense::Scratch tile;
            original::FoldBank<8, 8> original;
            post::ScoredPostAttentionScratch<MaxExperts, 16, dense::Threads> routing;
        } scratch;
        if constexpr (SingleTerm)
        {
            dense::publishRounded(b.hidden, b.roundedPlane, b.hiddenWidth, rows, grid);
            const dense::Projection p{b.router, b.rawLogits, b.experts, b.hiddenWidth};
            for (auto work = blockIdx.x; work < dense::tasks(rows, b.experts); work += gridDim.x)
                dense::project(p, scratch.tile, work, rows, b.roundedPlane);
        }
        else
        {
            const auto across = dense::ceilTiles(b.experts, 8u);
            for (auto work = blockIdx.x; work < dense::ceilTiles(rows, 8u) * across; work += gridDim.x)
            {
                const auto row = work / across * 8u, expert = work % across * 8u;
                original::publish(b.hidden + std::size_t(row) * b.hiddenWidth,
                    reinterpret_cast<const __nv_bfloat16 *>(b.router) + std::size_t(expert) * b.hiddenWidth,
                    b.rawLogits + std::size_t(row) * b.experts + expert, b.hiddenWidth, b.experts,
                    min(rows - row, 8u), min(b.experts - expert, 8u), scratch.original);
            }
        }
        grid.sync();
        for (auto i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * b.experts; i += gridDim.x * blockDim.x)
            b.scores[i] = b.rawLogits[i];
        grid.sync();
        post::publishScoredPostAttentionRoutes({{int(b.experts), Top, b.bias, nullptr, 0, nullptr, nullptr, 0, 0},
            1.5f, b.scores, b.ids, b.weights}, rows, scratch.routing, grid);
    }

    __global__ void selectPairedShared(cudaGraphDeviceNode_t handle, PairedSharedReplay b)
    {
        const auto rows = *b.live;
        if (rows > b.capacity) __trap();
        const unsigned grid = min(Resident, (rows + 31u) / 32u * 16u);
        if ((grid && cudaGraphKernelNodeSetGridDim(handle, dim3(grid)) != cudaSuccess) ||
            cudaGraphKernelNodeSetEnabled(handle, grid != 0u) != cudaSuccess) __trap();
    }

    template<bool Paired>
    __global__ __launch_bounds__(256) void replayShared(const __grid_constant__ PairedSharedReplay b)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        const auto rows = *b.live;
        if (!rows || rows > b.capacity || gridDim.x != min(Resident, (rows + 31u) / 32u * 16u)) __trap();
        post::NativeDenseSharedPrefill a{};
        a.operandLimit = 10.0f;
        a.gateUp.input = b.hidden;
        a.gateUp.count = 2;
        a.gateUp.reduction = 4096;
        a.gateUp.fixedKDouble = true;
        a.down.input = b.middle;
        a.down.count = 1;
        a.down.reduction = 1024;
        a.down.fixedKDouble = true;
        const auto bind = [](auto &p, const void *weight, float *output, unsigned n) {
            p.kind = post::wave::ResidentProjectionEncoding::BF16;
            p.floating = weight;
            p.output = output;
            p.columns = n;
        };
        bind(a.gateUp.projections[0], b.gateWeight, b.middle, 1024);
        bind(a.gateUp.projections[1], b.upWeight, b.up, 1024);
        bind(a.down.projections[0], b.downWeight, b.down, 4096);
        if constexpr (Paired) if (!post::usesPairedSharedTiles(a)) __trap();
        __shared__ post::wave::ResidentProjectionScratch bank;
        const auto grid = cooperative_groups::this_grid();
        if constexpr (Paired)
            post::publishDenseSharedPrefill<::llaminar2::cuda::prefill::ResidentBK64TileDomain::Q8Only, true>(a, rows, bank, grid);
        else
        {
            // Fixed-BF16 reference only: do not instantiate unrelated packed
            // device symbols in this standalone test translation unit.
            namespace fixed = ::llaminar2::cuda::resident_fixed_k_double;
            const auto wave = [&](const fixed::Projection &p) {
                const unsigned panels = p.columns / fixed::wide::columns;
                const unsigned rowTiles = (rows + fixed::wide::rows - 1) / fixed::wide::rows;
                for (auto work = blockIdx.x; work < rowTiles * panels; work += gridDim.x)
                {
                    const unsigned r = work / panels * fixed::wide::rows;
                    fixed::wide::asyncTile(p, r, min(rows - r, fixed::wide::rows),
                        work % panels * fixed::wide::columns, bank.doubleWide);
                }
            };
            wave({b.hidden, b.gateWeight, b.middle, 1024, 4096, 4096, 1024});
            wave({b.hidden, b.upWeight, b.up, 1024, 4096, 4096, 1024});
            grid.sync();
            for (auto i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * 1024u; i += gridDim.x * blockDim.x)
            {
                const float g = fminf(b.middle[i], 10.0f);
                const float u = fminf(fmaxf(b.up[i], -10.0f), 10.0f);
                b.middle[i] = (g / (1.0f + expf(-g))) * u;
            }
            grid.sync();
            wave({b.middle, b.downWeight, b.down, 4096, 1024, 1024, 4096});
            grid.sync();
        }
#else
        (void)b;
        __trap();
#endif
    }

    template<bool SingleTerm>
    cudaError_t record(cudaStream_t stream, InlinePostReplay b)
    {
        cudaGraphDeviceNode_t unbound{};
        void *controllerArgs[]{&unbound, &b}, *workArgs[]{&b};
        cudaKernelNodeParams control{.func = reinterpret_cast<void *>(selectReplay<SingleTerm>),
            .gridDim = dim3(1), .blockDim = dim3(1), .kernelParams = controllerArgs};
        cudaKernelNodeParams work{.func = reinterpret_cast<void *>(replay<SingleTerm>),
            .gridDim = dim3(1), .blockDim = dim3(dense::Threads), .kernelParams = workArgs};
        return appendCUDADeferredKernelLaunch(stream, control, 2u, work, CUDACapturedKernelGrid::Cooperative);
    }
#endif
}

bool checkPairedSharedDispatch()
{
    using Encoding = post::wave::ResidentProjectionEncoding;
    constexpr Encoding encodings[]{Encoding::Packed, Encoding::F32, Encoding::F16, Encoding::BF16};
    alignas(16) float aligned[8]{};
    post::NativeDenseSharedPrefill a{};
    a.gateUp.input = aligned;
    a.gateUp.count = 2;
    a.down.count = 1;
    a.gateUp.fixedKDouble = a.down.fixedKDouble = true;
    a.gateUp.reduction = 4096;
    a.down.reduction = 1024;
    auto &g = a.gateUp.projections[0], &u = a.gateUp.projections[1], &d = a.down.projections[0];
    g.columns = u.columns = 1024;
    d.columns = 4096;
    g.output = aligned;
    g.floating = u.floating = d.floating = aligned;
    for (auto gate : encodings) for (auto up : encodings) for (auto down : encodings)
    {
        g.kind = gate; u.kind = up; d.kind = down;
        const bool hot = gate == Encoding::BF16 && up == Encoding::BF16 && down == Encoding::BF16;
        // Packed subsumes every native codebook here; sweep the complete
        // descriptor byte in each slot to detect accidental specialization.
        for (unsigned id = 0; id < 256; ++id)
        {
            g.packed.weights.codebook_id = u.packed.weights.codebook_id = d.packed.weights.codebook_id = id;
            const auto expected = hot ? post::SharedPostEntry::Paired : post::SharedPostEntry::General;
            if (post::resolveSharedPostEntry(a, true, 9, 0) != expected ||
                post::resolveSharedPostEntry(a, false, 9, 0) != post::SharedPostEntry::General ||
                post::resolveSharedPostEntry(a, true, 8, 9) != post::SharedPostEntry::General) return false;
        }
        for (auto *width : {&g.columns, &u.columns, &d.columns})
        {
            --*width;
            if (post::resolveSharedPostEntry(a, true, 9, 0) != post::SharedPostEntry::General) return false;
            ++*width;
        }
    }
    return true;
}

cudaError_t recordPairedSharedReplay(cudaStream_t stream, PairedSharedReplay b, bool paired)
{
#if CUDART_VERSION >= 13000
    if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread || !b.hidden || !b.gateWeight ||
        !b.upWeight || !b.downWeight || !b.middle || !b.up || !b.down || !b.live || !b.capacity) return cudaErrorInvalidValue;
    cudaGraphDeviceNode_t unbound{};
    void *controlArgs[]{&unbound, &b}, *workArgs[]{&b};
    cudaKernelNodeParams control{.func = reinterpret_cast<void *>(selectPairedShared),
        .gridDim = dim3(1), .blockDim = dim3(1), .kernelParams = controlArgs};
    cudaKernelNodeParams work{.func = paired ? reinterpret_cast<void *>(replayShared<true>) : reinterpret_cast<void *>(replayShared<false>),
        .gridDim = dim3(1), .blockDim = dim3(256), .kernelParams = workArgs};
    return appendCUDADeferredKernelLaunch(stream, control, 2u, work, CUDACapturedKernelGrid::Cooperative);
#else
    (void)stream; (void)b; (void)paired;
    return cudaErrorNotSupported;
#endif
}

cudaError_t recordInlinePostReplay(cudaStream_t stream, InlinePostReplay b, InlinePostReplayMember member)
{
#if CUDART_VERSION >= 13000
    if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread || !b.hidden || !b.bias || !b.router ||
        !b.rawLogits || !b.scores || !b.ids || !b.weights || !b.live || !b.issued || !b.capacity || !b.hiddenWidth ||
        b.experts < Top || b.experts > MaxExperts) return cudaErrorInvalidValue;
    switch (member)
    {
    case InlinePostReplayMember::RoundedRouter:
        if (!b.roundedPlane || reinterpret_cast<std::uintptr_t>(b.roundedPlane) % 16u) return cudaErrorInvalidValue;
        return record<true>(stream, b);
    case InlinePostReplayMember::OriginalRouter: return record<false>(stream, b);
    }
    return cudaErrorInvalidValue;
#else
    (void)stream; (void)b; (void)member;
    return cudaErrorNotSupported;
#endif
}
} // namespace llaminar2::test
