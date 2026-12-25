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
    /** @brief One warp per block of 32 values. */
    __global__ void encodeDraftHeadKernel(const std::uint16_t *weights, int first, int columns, int width, std::int8_t *codes, std::uint16_t *scales)
    {
        const int lane = threadIdx.x & 31, perColumn = width / CUDADraftHeadPlane::kBlock, step = static_cast<int>(gridDim.x);
        for (int column = blockIdx.x; column < columns; column += step)
        {
            for (int block = threadIdx.x >> 5; block < perColumn; block += blockDim.x / 32)
            {
                const std::size_t at = static_cast<std::size_t>(column) * width + block * CUDADraftHeadPlane::kBlock + lane;
                float scale;
                const unsigned bits = weights[static_cast<std::size_t>(first) * width + at];
                // Codes belong to the rounded scale: the largest value may then need more than 127 of them.
                (void)draft_head::roundBlock(__uint_as_float(bits << 16), scale);
                const __half stored = __float2half_ru(scale * CUDADraftHeadPlane::kScaleUnit);
                const float unit = __half2float(stored) * draft_head::kPerScaleUnit;
                const float x = __uint_as_float(bits << 16);
                codes[at] = static_cast<std::int8_t>(unit > 0.f ? rintf(__fdiv_rn(x, unit)) : 0.f);
                if (!lane) scales[static_cast<std::size_t>(column) * perColumn + block] = __half_as_ushort(stored);
            }
        }
    }

    /** @brief A block holds all rounded rows, a warp one column. The next column travels during the products of this one. */
    __global__ __launch_bounds__(256, CUDADraftHeadPlane::kResidents) void projectDraftHeadKernel(const CUDADraftHeadPlane plane, const float *hidden, int rows, float *logits)
    {
        __shared__ draft_head::Row held[CUDADraftHeadPlane::kMaxRows];
#pragma unroll 1
        for (int row = 0; row < rows; ++row) draft_head::round(hidden + static_cast<std::size_t>(row) * plane.width, plane.width, held[row]);
        const int step = static_cast<int>(gridDim.x) * 8;
        int column = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
        draft_head::Column arriving;
        draft_head::request(plane, column, arriving);
#pragma unroll 1
        for (; column < plane.columns; column += step)
        {
            const draft_head::Column now = arriving;
            draft_head::request(plane, column + step, arriving);
#pragma unroll 1
            for (int row = 0; row < rows; ++row)
            {
                const float value = draft_head::project(held[row], now, plane.width);
                if (!(threadIdx.x & 31u)) logits[static_cast<std::size_t>(row) * plane.columns + column] = value;
            }
        }
    }
}

void CUDADraftHeadPlane::record(const float *hidden, int rows, float *logits, int processors, void *stream) const
{
    if (!codes || !scales || !admits(width) || columns <= 0 || !hidden || !logits || rows <= 0 || rows > kMaxRows || processors <= 0 || reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        throw std::invalid_argument("DeepSeek-V4 draft head: incomplete operands for the projection");
    projectDraftHeadKernel<<<std::min((columns + 7) / 8, processors * kResidents), 256, 0, static_cast<cudaStream_t>(stream)>>>(*this, hidden, rows, logits);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DeepSeek-V4 draft head: the projection was not launched");
}

CUDADraftHeadPlane CUDADraftHeadPlane::encode(const std::uint16_t *weights, int first, int columns, int width, std::span<std::byte> storage, void *stream)
{
    if (!weights || first < 0 || columns <= 0 || !admits(width) || storage.size() < bytes(columns, width) ||
        reinterpret_cast<std::uintptr_t>(storage.data()) % 16u || reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        throw std::invalid_argument("DeepSeek-V4 draft head: incomplete operands for the eight-bit copy");
    auto *const codes = reinterpret_cast<std::int8_t *>(storage.data());
    auto *const scales = reinterpret_cast<std::uint16_t *>(storage.data() + static_cast<std::size_t>(columns) * width);
    encodeDraftHeadKernel<<<std::min(columns, 1024), 256, 0, static_cast<cudaStream_t>(stream)>>>(weights, first, columns, width, codes, scales);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DeepSeek-V4 draft head: the eight-bit copy was not launched");
    return {codes, scales, first, columns, width};
}
} // namespace llaminar2::deepseek4
