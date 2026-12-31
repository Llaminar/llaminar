/** @file CUDADeepSeekV4DraftHead.cu
 * @brief Cold encoder of CUDADraftHeadPlane, and the projection of the rows of a draft block.
 */
#include "CUDADeepSeekV4DraftHead.cuh"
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

    /** @brief Project up to 16 rows per pass over the 8-bit head plane using 2x36 KB dynamic SMEM (reads the plane once for n=8, k=2!). */
    __global__ __launch_bounds__(256, CUDADraftHeadPlane::kResidents) void projectDraftHeadBatchKernel(
        const CUDADraftHeadPlane plane, const float *hidden, int requests, int proposals, int blockStride, float *logits)
    {
        extern __shared__ unsigned char dynSmem[];
        auto *const held = reinterpret_cast<draft_head::Rows *>(dynSmem);
        const int totalRows = requests * proposals;
        const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, blocks = plane.width / CUDADraftHeadPlane::kBlock, step = static_cast<int>(gridDim.x) * 8;
#pragma unroll 1
        for (int base = 0; base < totalRows; base += 16)
        {
            const int rem = totalRows - base;
            const int n0 = rem < 8 ? rem : 8;
            const int n1 = rem > 8 ? ((rem - 8) < 8 ? (rem - 8) : 8) : 0;
#pragma unroll 1
            for (int r = 0; r < n0; ++r)
            {
                const int idx = base + r, req = idx / proposals, loc = idx % proposals;
                draft_head::round(hidden + static_cast<std::size_t>(req * blockStride + loc) * plane.width, plane.width, r, held[0]);
            }
#pragma unroll 1
            for (int r = 0; r < n1; ++r)
            {
                const int idx = base + 8 + r, req = idx / proposals, loc = idx % proposals;
                draft_head::round(hidden + static_cast<std::size_t>(req * blockStride + loc) * plane.width, plane.width, r, held[1]);
            }
            draft_head::Chunk arriving;
            int group = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
            draft_head::request(plane, group, 0, arriving);
#pragma unroll 1
            for (; group * CUDADraftHeadPlane::kGroup < plane.columns; group += step)
            {
                float sum0[4] = {}, sum1[4] = {};
#pragma unroll 1
                for (int first = 0; first < blocks; first += draft_head::kAhead)
                {
                    const draft_head::Chunk now = arriving;
                    const bool last = first + draft_head::kAhead == blocks;
                    draft_head::request(plane, last ? group + step : group, last ? 0 : first + draft_head::kAhead, arriving);
                    draft_head::accumulate(now, held[0], first, sum0);
                    if (n1 > 0) draft_head::accumulate(now, held[1], first, sum1);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int column = group * CUDADraftHeadPlane::kGroup + g + 8 * (i >> 1);
                    const int rLocal = 2 * t + (i & 1);
                    if (column < plane.columns)
                    {
                        if (rLocal < n0) logits[static_cast<std::size_t>(base + rLocal) * plane.columns + column] = sum0[i];
                        if (rLocal < n1) logits[static_cast<std::size_t>(base + 8 + rLocal) * plane.columns + column] = sum1[i];
                    }
                }
            }
            if (base + 16 < totalRows) __syncthreads();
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
    const std::size_t smem = (requests * proposals > 8 ? 2u : 1u) * sizeof(draft_head::Rows);
    if (smem > 48u * 1024u)
    {
        const cudaError_t attr = cudaFuncSetAttribute(projectDraftHeadBatchKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        if (attr != cudaSuccess) throw std::runtime_error("DeepSeek-V4 draft head: failed to raise dynamic shared memory limit");
    }
    projectDraftHeadBatchKernel<<<std::min((groups(columns) + 7) / 8, processors * kResidents), 256, smem, static_cast<cudaStream_t>(stream)>>>(
        *this, hidden, requests, proposals, blockStride, logits);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DeepSeek-V4 draft head: the batched projection was not launched");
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
