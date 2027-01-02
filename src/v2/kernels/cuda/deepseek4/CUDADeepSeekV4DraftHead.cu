/** @file CUDADeepSeekV4DraftHead.cu
 * @brief Cold encoder of CUDADraftHeadPlane, and the projection of the rows of a draft block.
 */
#include "CUDADeepSeekV4DraftHead.cuh"
#include "backends/cuda/CUDADriverApi.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
    /** @brief One warp per block of 32 values. Writes every byte of the plane, also those of the zero columns behind the last one. */
    __global__ void encodeDraftHeadKernel(const std::uint16_t *weights, int first, int columns, int width, std::int8_t *codes, std::uint16_t *scales)
    {
        constexpr int kGroup = CUDADraftHeadPlane::kGroup, kBlock = CUDADraftHeadPlane::kBlock;
        const int k = threadIdx.x & 31, perColumn = width / kBlock, step = static_cast<int>(gridDim.x);
        for (int column = blockIdx.x; column < (columns + kGroup - 1) / kGroup * kGroup; column += step)
        {
            const int pair = column % kGroup & 7, high = column % kGroup >> 3;
            for (int block = threadIdx.x >> 5; block < perColumn; block += blockDim.x / 32)
            {
                const unsigned bits = column < columns ? weights[(static_cast<std::size_t>(first) + column) * width + block * kBlock + k] : 0u;
                const float x = __uint_as_float(bits << 16);
                float scale;
                (void)draft_head::roundBlock(x, scale);
                // Codes belong to the stored scale. It is rounded up, so none needs more than 127.
                const __half stored = __float2half_ru(scale * CUDADraftHeadPlane::kScaleUnit);
                const float unit = __half2float(stored) * draft_head::kPerScaleUnit;
                const std::size_t at = static_cast<std::size_t>(column / kGroup) * perColumn + block;
                codes[at * 512 + (4 * pair + (k & 15) / 4) * 16 + (high + 2 * (k >> 4)) * 4 + (k & 3)] = static_cast<std::int8_t>(unit > 0.f ? rintf(__fdiv_rn(x, unit)) : 0.f);
                if (!k) scales[(at - block % 4) * 16 + pair * 8 + block % 4 * 2 + high] = __half_as_ushort(stored);
            }
        }
    }

    __global__ __launch_bounds__(256, CUDADraftHeadPlane::kResidents) void projectDraftHeadKernel(const CUDADraftHeadPlane plane, const float *hidden, int rows, float *logits)
    {
        __shared__ draft_head::Rows held;
#pragma unroll 1
        for (int row = 0; row < rows; ++row) draft_head::round(hidden + static_cast<std::size_t>(row) * plane.width, plane.width, row, held);
        draft_head::project(plane, held, [&](int column, int row, float value) {
            if (row < rows) logits[static_cast<std::size_t>(row) * plane.columns + column] = value;
        });
    }

    /** @brief Project up to 8*kBanks rows per pass over the 8-bit head plane using kBanks x 36 KiB dynamic SMEM (1 pass for 16 rows at kBanks=2 or 24 rows at kBanks=3 on Hopper). */
    template <int kBanks>
    __global__ __launch_bounds__(256, CUDADraftHeadPlane::kResidents) void projectDraftHeadBatchKernel(
        const CUDADraftHeadPlane plane, const float *hidden, int requests, int proposals, int blockStride, float *logits)
    {
        static_assert(kBanks >= 1 && kBanks <= 3);
        constexpr int kPassRows = kBanks * 8;
        // Multi-bank passes perform 2x-3x the tensor-core work per prefetched block, so a 4-block double-buffer
        // hides global weight latency while cutting Chunk register live state in half (zero spills across sm_80-sm_90).
        constexpr int kStep = kBanks >= 2 ? 4 : draft_head::kAhead;
        extern __shared__ unsigned char dynSmem[];
        auto *const held = reinterpret_cast<draft_head::Rows *>(dynSmem);
        const int totalRows = requests * proposals;
        const int blocks = plane.width / CUDADraftHeadPlane::kBlock;
        const int step = static_cast<int>(gridDim.x) * 8;
#pragma unroll 1
        for (int base = 0; base < totalRows; base += kPassRows)
        {
            const int passN = totalRows - base < kPassRows ? totalRows - base : kPassRows;
            {
                int req = base / proposals, loc = base % proposals;
#pragma unroll 1
                for (int r = 0; r < passN; ++r)
                {
                    draft_head::roundNoSync(hidden + static_cast<std::size_t>(req * blockStride + loc) * plane.width, plane.width, r & 7, held[r >> 3]);
                    if (++loc == proposals)
                    {
                        loc = 0;
                        ++req;
                    }
                }
            }
            __syncthreads();
            draft_head::Chunk<kStep> arriving;
            int group = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
            draft_head::request<kStep>(plane, group, 0, arriving);
#pragma unroll 1
            for (; group * CUDADraftHeadPlane::kGroup < plane.columns; group += step)
            {
                float sum[kBanks][4] = {};
#pragma unroll 1
                for (int first = 0; first < blocks; first += kStep)
                {
                    const draft_head::Chunk<kStep> now = arriving;
                    const bool last = first + kStep == blocks;
                    draft_head::request<kStep>(plane, last ? group + step : group, last ? 0 : first + kStep, arriving);
                    draft_head::accumulateBanks<kBanks, kStep>(now, held, first, sum);
                }
                const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
                for (int bank = 0; bank < kBanks; ++bank)
                {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        const int column = group * CUDADraftHeadPlane::kGroup + g + 8 * (i >> 1);
                        const int rLocal = bank * 8 + 2 * t + (i & 1);
                        if (column < plane.columns && rLocal < passN)
                            logits[static_cast<std::size_t>(base + rLocal) * plane.columns + column] = sum[bank][i];
                    }
                }
            }
            if (base + kPassRows < totalRows) __syncthreads();
        }
    }
}

void CUDADraftHeadPlane::record(const float *hidden, int rows, float *logits, int processors, void *stream) const
{
    if (!codes || !scales || !admits(width) || columns <= 0 || !hidden || !logits || rows <= 0 || rows > kMaxRows || processors <= 0 || reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        throw std::invalid_argument("DeepSeek-V4 draft head: incomplete operands for the projection");
    projectDraftHeadKernel<<<std::min((groups(columns) + 7) / 8, processors * kResidents), 256, 0, static_cast<cudaStream_t>(stream)>>>(*this, hidden, rows, logits);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DeepSeek-V4 draft head: the projection was not launched");
}

void CUDADraftHeadPlane::recordBatch(const float *hidden, int requests, int proposals, int blockStride, float *logits, int processors, void *stream) const
{
    if (requests == 1 && blockStride == proposals) { record(hidden, proposals, logits, processors, stream); return; }
    if (!codes || !scales || !admits(width) || columns <= 0 || !hidden || !logits || requests <= 0 || proposals <= 0 || blockStride < proposals || processors <= 0 || reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        throw std::invalid_argument("DeepSeek-V4 draft head: incomplete operands for the batched projection");
    const int totalRows = requests * proposals;
    const auto native = static_cast<cudaStream_t>(stream);
    int dev = -1;
    CUcontext currentCtx = nullptr, streamCtx = nullptr;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 ||
        CUDADriverApi::instance().ctxGetCurrent(&currentCtx) != CUDA_SUCCESS || !currentCtx ||
        CUDADriverApi::instance().streamGetCtx(native, &streamCtx) != CUDA_SUCCESS || streamCtx != currentCtx)
        throw std::invalid_argument("DeepSeek-V4 draft head: current CUDA device must own the explicit stream");
    const auto &hwInv = cudaHardwareMetadata();
    if (static_cast<std::size_t>(dev) >= hwInv.size())
        throw std::out_of_range("DeepSeek-V4 draft head: CUDA device ordinal outside admitted hardware inventory");
    const std::size_t maxOptinSmem = hwInv.at(dev).shared_memory_optin_per_block;
    const auto launch = [&]<int kBanks>() {
        constexpr std::size_t smem = static_cast<std::size_t>(kBanks) * sizeof(draft_head::Rows);
        const auto kernel = projectDraftHeadBatchKernel<kBanks>;
        if constexpr (smem > 48u * 1024u)
        {
            const cudaError_t attr = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
            if (attr != cudaSuccess) throw std::runtime_error("DeepSeek-V4 draft head: failed to raise dynamic shared memory limit");
            (void)cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        }
        kernel<<<std::min((groups(columns) + 7) / 8, processors * kResidents), 256, smem, native>>>(
            *this, hidden, requests, proposals, blockStride, logits);
        if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DeepSeek-V4 draft head: the batched projection was not launched");
    };
    if (totalRows > 16 && maxOptinSmem >= 3u * sizeof(draft_head::Rows))
        launch.template operator()<3>();
    else if (totalRows > 8 && maxOptinSmem >= 2u * sizeof(draft_head::Rows))
        launch.template operator()<2>();
    else
        launch.template operator()<1>();
}

CUDADraftHeadPlane CUDADraftHeadPlane::encode(const std::uint16_t *weights, int first, int columns, int width, std::span<std::byte> storage, void *stream)
{
    if (!weights || first < 0 || columns <= 0 || !encodes(width) || storage.size() < bytes(columns, width) ||
        reinterpret_cast<std::uintptr_t>(storage.data()) % 16u || reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        throw std::invalid_argument("DeepSeek-V4 draft head: incomplete operands for the eight-bit copy");
    auto *const codes = reinterpret_cast<std::int8_t *>(storage.data());
    auto *const scales = reinterpret_cast<std::uint16_t *>(storage.data() + static_cast<std::size_t>(groups(columns)) * kGroup * width);
    encodeDraftHeadKernel<<<std::min(groups(columns) * kGroup, 1024), 256, 0, static_cast<cudaStream_t>(stream)>>>(weights, first, columns, width, codes, scales);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DeepSeek-V4 draft head: the eight-bit copy was not launched");
    return {codes, scales, first, columns, width};
}
} // namespace llaminar2::deepseek4
