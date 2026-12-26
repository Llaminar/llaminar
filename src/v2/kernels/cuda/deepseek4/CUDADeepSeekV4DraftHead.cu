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
}

void CUDADraftHeadPlane::record(const float *hidden, int rows, float *logits, int processors, void *stream) const
{
    if (!codes || !scales || !admits(width) || columns <= 0 || !hidden || !logits || rows <= 0 || rows > kMaxRows || processors <= 0 || reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        throw std::invalid_argument("DeepSeek-V4 draft head: incomplete operands for the projection");
    projectDraftHeadKernel<<<std::min((groups(columns) + 7) / 8, processors * kResidents), 256, 0, static_cast<cudaStream_t>(stream)>>>(*this, hidden, rows, logits);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DeepSeek-V4 draft head: the projection was not launched");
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
