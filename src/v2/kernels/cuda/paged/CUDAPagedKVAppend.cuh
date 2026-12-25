/**
 * @file CUDAPagedKVAppend.cuh
 * @brief Encode new K and V rows into the pages of their requests.
 *
 * A unit is one KV head of one row. K and V of a unit are written by one block. The
 * first row of a page also writes the key basis, so that every page can be read alone.
 */
#pragma once

#include "kernels/cuda/paged/CUDAPagedAttentionBody.cuh"

namespace llaminar2::cuda::paged
{
/** @brief Sum in a fixed order: within warps, then over warps. Every lane of the block takes part. */
__device__ __forceinline__ float blockSum(float value, float *shared)
{
    for (int mask = 16; mask; mask /= 2) value += __shfl_xor_sync(0xffffffffu, value, mask);
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = value;
    __syncthreads();
    value = 0.0f;
    for (unsigned w = 0; w < blockDim.x / 32; ++w) value += shared[w];
    __syncthreads();
    return value;
}
__device__ __forceinline__ float blockMax(float value, float *shared)
{
    for (int mask = 16; mask; mask /= 2) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask));
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = value;
    __syncthreads();
    for (unsigned w = 0; w < blockDim.x / 32; ++w) value = fmaxf(value, shared[w]);
    __syncthreads();
    return value;
}

/** @return Smallest code whose cubic boundary lies above @p magnitude. The order of the products is part of the format. */
__device__ __forceinline__ int anchoredCode(float magnitude, float highest)
{
    const float scaled = magnitude * 64516.0f; // 254^2
    int low = 0, high = 127;
    for (int step = 0; step < 7; ++step)
    {
        const int middle = (low + high) / 2, odd = 2 * middle + 1;
        if (scaled < highest * static_cast<float>(odd * odd)) high = middle; else low = middle + 1;
    }
    return low;
}

/** @brief One KV head of up to @p Width coordinates per block. K and V are rows x KV heads x width. */
template <Codec C, int Width, class Work>
__global__ __launch_bounds__(Width, kBlocksPerSM) void appendRows(Section section, CodecTables tables, const Work *__restrict__ work,
    const float *__restrict__ K, const float *__restrict__ V, int heads, int width)
{
    __shared__ float shared[Width];
    const int d = threadIdx.x, units = work->rows * heads;
    for (int unit = blockIdx.x; unit < units; unit += gridDim.x)
    {
        const int i = unit / heads, head = unit % heads;
        const Row at = work->at(i);
        const serving_pages::PageEntry *entries = section.entries(at.request);
        const std::uint32_t page = at.position / section.page_rows, in_page = at.position % section.page_rows;
        std::uint8_t *row = section.rowOf(entries[page], in_page);
        std::uint8_t *to_k = row + head * section.key_head_bytes, *to_v = row + section.value_offset + head * section.value_head_bytes;
        const std::size_t from = (static_cast<std::size_t>(i) * heads + head) * width + d;
        const bool live = d < width;
        const float k = live ? K[from] : 0.0f, v = live ? V[from] : 0.0f;

        if constexpr (C == Codec::FP32) { if (live) { reinterpret_cast<float *>(to_k)[d] = k; reinterpret_cast<float *>(to_v)[d] = v; } }
        else if constexpr (C == Codec::FP16)
        {
            if (!live) continue;
            reinterpret_cast<__half *>(to_k)[d] = __float2half_rn(k);
            reinterpret_cast<__half *>(to_v)[d] = __float2half_rn(v);
        }
        else if constexpr (C == Codec::BF16)
        {
            if (!live) continue;
            reinterpret_cast<__nv_bfloat16 *>(to_k)[d] = __float2bfloat16_rn(k);
            reinterpret_cast<__nv_bfloat16 *>(to_v)[d] = __float2bfloat16_rn(v);
        }
        const auto writeQ81 = [&](float x, std::uint8_t *to) {
            if (d / 32 * 32 < width) kv_hadamard::quantizeWarp32ToQ81Block(x, reinterpret_cast<Q8_1Block *>(to) + d / 32, d % 32);
        };
        if constexpr (C == Codec::Q8_1)
        {
            const auto basis = width & (width - 1) ? kv_hadamard::KVHadamardBasis::None : kv_hadamard::KVHadamardBasis::FullHead;
            writeQ81(kv_hadamard::applyForwardHadamardBlockCoop(k, shared, d, width, basis), to_k);
            writeQ81(kv_hadamard::applyForwardHadamardBlockCoop(v, shared, d, width, basis), to_v);
        }
        if constexpr (isAnchored(C)) // Width is the head width of these codecs.
        {
            // The basis is the key at position 0. It may be a row of this step, whose page another block writes.
            const std::int64_t first = static_cast<std::int64_t>(i) - at.position;
            const bool here = first >= 0 && work->at(first).request == at.request && work->at(first).position == 0u;
            const float basis = here ? K[(static_cast<std::size_t>(first) * heads + head) * Width + d]
                                     : section.basisOf(entries[0])[head * Width + d];
            if (in_page == 0u) section.basisOf(entries[page])[head * Width + d] = basis;

            const float distance = k - basis, highest = blockMax(fabsf(distance), shared);
            if (d == 0) *reinterpret_cast<float *>(to_k) = highest * AttentionKeyQ8Block<Width>::INVERSE_MAX_CODE_SQUARED;
            const int code = highest == 0.0f ? 0 : anchoredCode(fabsf(distance), highest);
            reinterpret_cast<std::int8_t *>(to_k + sizeof(float))[d] = static_cast<std::int8_t>(distance < 0.0f ? -code : code);
        }
        if constexpr (C == Codec::AnchoredQ8_1) writeQ81(v, to_v);
        if constexpr (isTurbo(C))
        {
            const float norm = sqrtf(blockSum(v * v, shared));
            const float scale = norm > 1e-30f ? sqrtf(static_cast<float>(Width)) / norm : 0.0f;
            shared[d] = v * scale;
            __syncthreads();
            const float *rotation = tables.rotation + (static_cast<std::size_t>(head) * Width + d) * Width;
            float x = 0.0f;
            for (int j = 0; j < Width; ++j) x = fmaf(rotation[j], shared[j], x);
            __syncthreads();
            constexpr int kBits = C == Codec::AnchoredTQ4 ? 4 : 8;
            int index = 0;
            for (int step = 1 << (kBits - 1); step; step /= 2) if (x > tables.thresholds[index + step - 1]) index += step;
            const float centroid = tables.centroids[index];
            const float dot = blockSum(x * centroid, shared), square = blockSum(centroid * centroid, shared);
            if (d == 0)
            {
                reinterpret_cast<float *>(to_v)[0] = norm;
                reinterpret_cast<float *>(to_v)[1] = square > 0.0f ? norm * dot / square : 0.0f;
            }
            std::uint8_t *codes = to_v + 2 * sizeof(float);
            if constexpr (kBits == 8) codes[d] = static_cast<std::uint8_t>(index);
            else
            {
                auto *indices = reinterpret_cast<std::uint8_t *>(shared);
                indices[d] = static_cast<std::uint8_t>(index);
                __syncthreads();
                if (d < Width / 8)
                {
                    std::uint32_t low = 0, high = 0;
                    for (int j = 0; j < 8; ++j)
                    {
                        low |= (indices[d * 8 + j] & 7u) << (3 * j);
                        high |= ((indices[d * 8 + j] >> 3) & 1u) << j;
                    }
                    codes[d * 3] = static_cast<std::uint8_t>(low);
                    codes[d * 3 + 1] = static_cast<std::uint8_t>(low >> 8);
                    codes[d * 3 + 2] = static_cast<std::uint8_t>(low >> 16);
                    codes[Width * 3 / 8 + d] = static_cast<std::uint8_t>(high);
                }
                __syncthreads();
            }
        }
        __syncthreads(); // The next unit reuses the shared memory.
    }
}
} // namespace llaminar2::cuda::paged
