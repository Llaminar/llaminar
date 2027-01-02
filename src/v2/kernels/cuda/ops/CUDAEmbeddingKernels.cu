/**
 * @file CUDAEmbeddingKernels.cu
 * @brief Resident floating and original-source quantized embedding lookup.
 *
 * Quantized rows preserve their source codes, scales and minima. A launch-time
 * format specialization decodes only requested values through the common
 * source decoder; IQ tables are borrowed from the backend's existing immutable
 * generation owner. Replay performs no initialization, allocation or transfer.
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdint>

#include "CUDADSparkDraftInput.h"

#include <limits>
#include <stdexcept>
#include <string>

extern "C"
{
    // =========================================================================
    // FP32 Embedding Lookup (for FP32 tensors already on GPU via coherence)
    // =========================================================================

    /**
     * @brief CUDA kernel for FP32 embedding lookup
     *
     * Each thread handles one element: output[token_idx * d_model + dim_idx]
     */
    __global__ void embedding_lookup_kernel(
        const float *__restrict__ embed_data, // [vocab_size, d_model]
        const int *__restrict__ token_ids,    // [num_tokens]
        float *__restrict__ output,           // [num_tokens, d_model]
        int num_tokens,
        int d_model,
        int vocab_size,
        int vocab_offset)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total_elements = num_tokens * d_model;

        if (idx < total_elements)
        {
            int token_idx = idx / d_model;
            int dim_idx = idx % d_model;
            int token_id = token_ids[token_idx];

            // Vocab-parallel: offset token ID by this shard's base
            int local_id = token_id - vocab_offset;

            if (local_id < 0 || local_id >= vocab_size)
            {
                output[idx] = 0.0f;
                return;
            }

            output[idx] = embed_data[local_id * d_model + dim_idx];
        }
    }

    /**
     * @brief Launch FP32 embedding lookup kernel
     */
    cudaError_t launch_embedding_lookup(
        const float *embed_data,
        const int *token_ids,
        float *output,
        int num_tokens,
        int d_model,
        int vocab_size,
        int vocab_offset,
        cudaStream_t stream)
    {
        int total_elements = num_tokens * d_model;
        int block_size = 256;
        int grid_size = (total_elements + block_size - 1) / block_size;

        embedding_lookup_kernel<<<grid_size, block_size, 0, stream>>>(
            embed_data, token_ids, output, num_tokens, d_model, vocab_size, vocab_offset);

        return cudaGetLastError();
    }

    /**
     * @brief Column-wide FP32 embedding lookup reading only the device-counted live prefix.
     *
     * Grid is sized to `d_model` (zero idle blocks for any live count in `[1, capacity]`),
     * never reads `token_ids[live..capacity-1]`, and never overwrites output tail rows.
     */
    __global__ void embedding_lookup_counted_kernel(
        const float *__restrict__ embed_data,
        const int *__restrict__ token_ids,
        float *__restrict__ output,
        int capacity,
        const int *__restrict__ live_rows,
        int d_model,
        int vocab_size,
        int vocab_offset)
    {
        const int dim_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (dim_idx >= d_model)
            return;
        const int live = *live_rows;
        if (live <= 0 || live > capacity)
            __trap();
        for (int row = static_cast<int>(blockIdx.y); row < live; row += static_cast<int>(gridDim.y))
        {
            const int64_t local_id = int64_t(token_ids[row]) - int64_t(vocab_offset);
            const size_t out_idx = size_t(row) * size_t(d_model) + size_t(dim_idx);
            output[out_idx] = (local_id < 0 || local_id >= vocab_size)
                                  ? 0.0f
                                  : embed_data[size_t(local_id) * size_t(d_model) + size_t(dim_idx)];
        }
    }

    /** @brief Launch device-counted FP32 embedding lookup. */
    cudaError_t launch_embedding_lookup_counted(
        const float *embed_data,
        const int *token_ids,
        float *output,
        int capacity,
        const int *live_rows,
        int d_model,
        int vocab_size,
        int vocab_offset,
        cudaStream_t stream)
    {
        if (!stream || !embed_data || !token_ids || !output || !live_rows || capacity <= 0 || d_model <= 0 || vocab_size <= 0 || vocab_offset < 0)
            return cudaErrorInvalidValue;
        constexpr int block_size = 256;
        const unsigned col_blocks = static_cast<unsigned>((d_model + block_size - 1) / block_size);
        const unsigned row_stripes = capacity >= 9 ? 8u : 1u;
        embedding_lookup_counted_kernel<<<dim3(col_blocks, row_stripes), block_size, 0, stream>>>(
            embed_data, token_ids, output, capacity, live_rows, d_model, vocab_size, vocab_offset);
        return cudaGetLastError();
    }

    // =========================================================================
    // Native 16-bit Floating Embedding Tables
    // =========================================================================

    /** @brief Convert native FP16 table elements to FP32 during lookup. */
    __global__ void embedding_lookup_fp16_source_kernel(
        const uint16_t *__restrict__ embed_data,
        const int *__restrict__ token_ids,
        float *__restrict__ output,
        int num_tokens,
        int d_model,
        int vocab_size,
        int vocab_offset)
    {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int total_elements = num_tokens * d_model;
        if (idx >= total_elements)
            return;

        const int token_idx = idx / d_model;
        const int dim_idx = idx % d_model;
        const int local_id = token_ids[token_idx] - vocab_offset;
        if (local_id < 0 || local_id >= vocab_size)
        {
            output[idx] = 0.0f;
            return;
        }

        const uint16_t source_bits = embed_data[local_id * d_model + dim_idx];
        output[idx] = __half2float(*reinterpret_cast<const __half *>(&source_bits));
    }

    /** @brief Convert native BF16 table elements to FP32 during lookup. */
    __global__ void embedding_lookup_bf16_source_kernel(
        const uint16_t *__restrict__ embed_data,
        const int *__restrict__ token_ids,
        float *__restrict__ output,
        int num_tokens,
        int d_model,
        int vocab_size,
        int vocab_offset)
    {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int total_elements = num_tokens * d_model;
        if (idx >= total_elements)
            return;

        const int token_idx = idx / d_model;
        const int dim_idx = idx % d_model;
        const int local_id = token_ids[token_idx] - vocab_offset;
        if (local_id < 0 || local_id >= vocab_size)
        {
            output[idx] = 0.0f;
            return;
        }

        const uint16_t source_bits = embed_data[local_id * d_model + dim_idx];
        output[idx] = __uint_as_float(static_cast<uint32_t>(source_bits) << 16);
    }

    /** @brief Launch native FP16-table to FP32 embedding lookup. */
    cudaError_t launch_embedding_lookup_fp16_source(
        const uint16_t *embed_data,
        const int *token_ids,
        float *output,
        int num_tokens,
        int d_model,
        int vocab_size,
        int vocab_offset,
        cudaStream_t stream)
    {
        const int total_elements = num_tokens * d_model;
        constexpr int block_size = 256;
        const int grid_size = (total_elements + block_size - 1) / block_size;
        embedding_lookup_fp16_source_kernel<<<grid_size, block_size, 0, stream>>>(
            embed_data, token_ids, output, num_tokens, d_model, vocab_size, vocab_offset);
        return cudaGetLastError();
    }

    /** @brief Launch native BF16-table to FP32 embedding lookup. */
    cudaError_t launch_embedding_lookup_bf16_source(
        const uint16_t *embed_data,
        const int *token_ids,
        float *output,
        int num_tokens,
        int d_model,
        int vocab_size,
        int vocab_offset,
        cudaStream_t stream)
    {
        const int total_elements = num_tokens * d_model;
        constexpr int block_size = 256;
        const int grid_size = (total_elements + block_size - 1) / block_size;
        embedding_lookup_bf16_source_kernel<<<grid_size, block_size, 0, stream>>>(
            embed_data, token_ids, output, num_tokens, d_model, vocab_size, vocab_offset);
        return cudaGetLastError();
    }

    /** @brief Column-wide FP16-table lookup reading only the device-counted live prefix. */
    __global__ void embedding_lookup_fp16_source_counted_kernel(
        const uint16_t *__restrict__ embed_data,
        const int *__restrict__ token_ids,
        float *__restrict__ output,
        int capacity,
        const int *__restrict__ live_rows,
        int d_model,
        int vocab_size,
        int vocab_offset)
    {
        const int dim_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (dim_idx >= d_model)
            return;
        const int live = *live_rows;
        if (live <= 0 || live > capacity)
            __trap();
        for (int row = static_cast<int>(blockIdx.y); row < live; row += static_cast<int>(gridDim.y))
        {
            const int64_t local_id = int64_t(token_ids[row]) - int64_t(vocab_offset);
            const size_t out_idx = size_t(row) * size_t(d_model) + size_t(dim_idx);
            if (local_id < 0 || local_id >= vocab_size)
            {
                output[out_idx] = 0.0f;
            }
            else
            {
                const uint16_t bits = embed_data[size_t(local_id) * size_t(d_model) + size_t(dim_idx)];
                output[out_idx] = __half2float(*reinterpret_cast<const __half *>(&bits));
            }
        }
    }

    /** @brief Column-wide BF16-table lookup reading only the device-counted live prefix. */
    __global__ void embedding_lookup_bf16_source_counted_kernel(
        const uint16_t *__restrict__ embed_data,
        const int *__restrict__ token_ids,
        float *__restrict__ output,
        int capacity,
        const int *__restrict__ live_rows,
        int d_model,
        int vocab_size,
        int vocab_offset)
    {
        const int dim_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (dim_idx >= d_model)
            return;
        const int live = *live_rows;
        if (live <= 0 || live > capacity)
            __trap();
        for (int row = static_cast<int>(blockIdx.y); row < live; row += static_cast<int>(gridDim.y))
        {
            const int64_t local_id = int64_t(token_ids[row]) - int64_t(vocab_offset);
            const size_t out_idx = size_t(row) * size_t(d_model) + size_t(dim_idx);
            if (local_id < 0 || local_id >= vocab_size)
            {
                output[out_idx] = 0.0f;
            }
            else
            {
                const uint16_t bits = embed_data[size_t(local_id) * size_t(d_model) + size_t(dim_idx)];
                output[out_idx] = __uint_as_float(static_cast<uint32_t>(bits) << 16);
            }
        }
    }

    /** @brief Launch device-counted FP16-table embedding lookup. */
    cudaError_t launch_embedding_lookup_fp16_source_counted(
        const uint16_t *embed_data,
        const int *token_ids,
        float *output,
        int capacity,
        const int *live_rows,
        int d_model,
        int vocab_size,
        int vocab_offset,
        cudaStream_t stream)
    {
        if (!stream || !embed_data || !token_ids || !output || !live_rows || capacity <= 0 || d_model <= 0 || vocab_size <= 0 || vocab_offset < 0)
            return cudaErrorInvalidValue;
        constexpr int block_size = 256;
        const unsigned col_blocks = static_cast<unsigned>((d_model + block_size - 1) / block_size);
        const unsigned row_stripes = capacity >= 9 ? 8u : 1u;
        embedding_lookup_fp16_source_counted_kernel<<<dim3(col_blocks, row_stripes), block_size, 0, stream>>>(
            embed_data, token_ids, output, capacity, live_rows, d_model, vocab_size, vocab_offset);
        return cudaGetLastError();
    }

    /** @brief Launch device-counted BF16-table embedding lookup. */
    cudaError_t launch_embedding_lookup_bf16_source_counted(
        const uint16_t *embed_data,
        const int *token_ids,
        float *output,
        int capacity,
        const int *live_rows,
        int d_model,
        int vocab_size,
        int vocab_offset,
        cudaStream_t stream)
    {
        if (!stream || !embed_data || !token_ids || !output || !live_rows || capacity <= 0 || d_model <= 0 || vocab_size <= 0 || vocab_offset < 0)
            return cudaErrorInvalidValue;
        constexpr int block_size = 256;
        const unsigned col_blocks = static_cast<unsigned>((d_model + block_size - 1) / block_size);
        const unsigned row_stripes = capacity >= 9 ? 8u : 1u;
        embedding_lookup_bf16_source_counted_kernel<<<dim3(col_blocks, row_stripes), block_size, 0, stream>>>(
            embed_data, token_ids, output, capacity, live_rows, d_model, vocab_size, vocab_offset);
        return cudaGetLastError();
    }


} // extern "C"

namespace {
/**
 * @brief Decode one exact original source value with a unique output writer.
 * @tparam Format Immutable source codebook selected before launch.
 * @param source Original packed table; no EmbedQ8 intermediate is present.
 * @param ids Live device token rows on the exact producer stream.
 * @param output Full-width FP32 activation rows.
 * @param total Number of live output elements.
 * @param width Logical row width, including partial final source blocks.
 * @param vocab Number of locally owned original vocabulary rows.
 * @param offset Global first vocabulary row of this shard.
 * @param row_bytes Exact source row stride from prepared layout.
 * @param tables Borrowed immutable backend IQ grid addresses.
 */
template<llaminar2::TensorType Format>
__global__ void cuda_embedding_native_source_kernel(
    const unsigned char *__restrict__ source, const int *__restrict__ ids,
    float *__restrict__ output, size_t total, int width, int vocab, int offset,
    size_t row_bytes, llaminar2::NativeEmbeddingIQTables tables)
{
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const size_t row = index / size_t(width);
    const size_t column = index % size_t(width);
    // Widen subtraction before range checking to avoid invalid-token overflow.
    const int64_t local = int64_t(ids[row]) - int64_t(offset);
    output[index] = local < 0 || local >= vocab ? 0.0f
        : llaminar2::native_embedding::decode<Format>(
            source + size_t(local) * row_bytes, column, tables);
}

/** @brief Authenticate the admitted original source layout and its immutable IQ grids. */
template<llaminar2::TensorType Format>
bool validatesNativeSource(int width, int vocab, llaminar2::NativeEmbeddingLayout layout,
    llaminar2::NativeEmbeddingIQTables tables)
{
    using Block = typename llaminar2::native_embedding::SourceBlock<Format>::type;
    const size_t blocks = size_t(width) / Block::BLOCK_SIZE + (size_t(width) % Block::BLOCK_SIZE != 0);
    if (layout.block_elements != Block::BLOCK_SIZE || layout.block_bytes != sizeof(Block) ||
        layout.blocks_per_row != blocks || layout.row_stride_bytes != blocks * sizeof(Block) ||
        size_t(vocab) > std::numeric_limits<size_t>::max() / layout.row_stride_bytes ||
        layout.byte_size != size_t(vocab) * layout.row_stride_bytes)
        return false;
    if constexpr (Format == llaminar2::TensorType::IQ1_S || Format == llaminar2::TensorType::IQ1_M)
        { if (!tables.iq1s) return false; }
    if constexpr (Format == llaminar2::TensorType::IQ2_XXS)
        { if (!tables.iq2xxs) return false; }
    if constexpr (Format == llaminar2::TensorType::IQ2_XS)
        { if (!tables.iq2xs) return false; }
    if constexpr (Format == llaminar2::TensorType::IQ2_S)
        { if (!tables.iq2s) return false; }
    if constexpr (Format == llaminar2::TensorType::IQ3_XXS)
        { if (!tables.iq3xxs) return false; }
    if constexpr (Format == llaminar2::TensorType::IQ3_S)
        { if (!tables.iq3s) return false; }
    return true;
}

/** @brief Record the ordinary gather from the shared exact source-format admission. */
template<llaminar2::TensorType Format>
cudaError_t launchNativeSource(const void *source, const int *ids, float *output,
    int rows, int width, int vocab, int offset, llaminar2::NativeEmbeddingLayout layout,
    llaminar2::NativeEmbeddingIQTables tables, cudaStream_t stream)
{
    if (!validatesNativeSource<Format>(width, vocab, layout, tables)) return cudaErrorInvalidValue;
    const size_t total = size_t(rows) * size_t(width);
    constexpr unsigned threads = 256;
    const size_t blocks_in_grid = total / threads + (total % threads != 0);
    if (blocks_in_grid > std::numeric_limits<unsigned>::max()) return cudaErrorInvalidValue;
    cuda_embedding_native_source_kernel<Format><<<unsigned(blocks_in_grid), threads, 0, stream>>>(
        static_cast<const unsigned char *>(source), ids, output, total, width, vocab, offset,
        layout.row_stride_bytes, tables);
    return cudaGetLastError();
}

/** @brief Column-wide native quantized decode reading only the device-counted live prefix. */
template<llaminar2::TensorType Format>
__global__ void cuda_embedding_native_source_counted_kernel(
    const unsigned char *__restrict__ source, const int *__restrict__ ids,
    float *__restrict__ output, int capacity, const int *__restrict__ live_rows,
    int width, int vocab, int offset, size_t row_bytes,
    llaminar2::NativeEmbeddingIQTables tables)
{
    const size_t column = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (column >= size_t(width)) return;
    const int live = *live_rows;
    if (live <= 0 || live > capacity) __trap();
    for (int row = static_cast<int>(blockIdx.y); row < live; row += static_cast<int>(gridDim.y))
    {
        const int64_t local = int64_t(ids[row]) - int64_t(offset);
        output[size_t(row) * size_t(width) + column] = local < 0 || local >= vocab ? 0.0f
            : llaminar2::native_embedding::decode<Format>(
                source + size_t(local) * row_bytes, column, tables);
    }
}

/** @brief Record the device-counted native source gather with striped column-wide launch sizing. */
template<llaminar2::TensorType Format>
cudaError_t launchNativeSourceCounted(const void *source, const int *ids, float *output,
    int capacity, const int *live_rows, int width, int vocab, int offset,
    llaminar2::NativeEmbeddingLayout layout, llaminar2::NativeEmbeddingIQTables tables,
    cudaStream_t stream)
{
    if (!validatesNativeSource<Format>(width, vocab, layout, tables)) return cudaErrorInvalidValue;
    constexpr unsigned threads = 256;
    const size_t blocks_in_grid = size_t(width) / threads + (size_t(width) % threads != 0);
    if (blocks_in_grid > std::numeric_limits<unsigned>::max()) return cudaErrorInvalidValue;
    const unsigned row_stripes = capacity >= 9 ? 8u : 1u;
    cuda_embedding_native_source_counted_kernel<Format><<<dim3(unsigned(blocks_in_grid), row_stripes), threads, 0, stream>>>(
        static_cast<const unsigned char *>(source), ids, output, capacity, live_rows, width, vocab, offset,
        layout.row_stride_bytes, tables);
    return cudaGetLastError();
}

/** @brief Dispatch the original quantized format inventory for either row-publication owner. */
template<class Launch>
cudaError_t dispatchNativeSource(llaminar2::TensorType type, const Launch &launch)
{
#define LLAMINAR_EMBED_SOURCE(TYPE) case llaminar2::TensorType::TYPE: return launch.template operator()<llaminar2::TensorType::TYPE>()
    switch (type)
    {
        LLAMINAR_EMBED_SOURCE(Q4_0);
        LLAMINAR_EMBED_SOURCE(Q4_1);
        LLAMINAR_EMBED_SOURCE(Q5_0);
        LLAMINAR_EMBED_SOURCE(Q5_1);
        LLAMINAR_EMBED_SOURCE(Q8_0);
        LLAMINAR_EMBED_SOURCE(Q8_1);
        LLAMINAR_EMBED_SOURCE(Q2_0);
        LLAMINAR_EMBED_SOURCE(Q2_K);
        LLAMINAR_EMBED_SOURCE(Q3_K);
        LLAMINAR_EMBED_SOURCE(Q4_K);
        LLAMINAR_EMBED_SOURCE(Q5_K);
        LLAMINAR_EMBED_SOURCE(Q6_K);
        LLAMINAR_EMBED_SOURCE(Q8_K);
        LLAMINAR_EMBED_SOURCE(IQ1_S);
        LLAMINAR_EMBED_SOURCE(IQ1_M);
        LLAMINAR_EMBED_SOURCE(IQ2_XXS);
        LLAMINAR_EMBED_SOURCE(IQ2_XS);
        LLAMINAR_EMBED_SOURCE(IQ2_S);
        LLAMINAR_EMBED_SOURCE(IQ3_XXS);
        LLAMINAR_EMBED_SOURCE(IQ3_S);
        LLAMINAR_EMBED_SOURCE(IQ4_NL);
        LLAMINAR_EMBED_SOURCE(IQ4_XS);
        LLAMINAR_EMBED_SOURCE(MXFP4);
    default: return cudaErrorInvalidValue;
    }
#undef LLAMINAR_EMBED_SOURCE
}

using llaminar2::TensorType;
using llaminar2::deepseek4::CUDADSparkDraftInput;

/** @brief Decode one original floating or packed input column, preserving its original FP32 rounding. */
template<TensorType Source>
__device__ __forceinline__ float draftEmbeddingColumn(const CUDADSparkDraftInput &a, int token, unsigned column)
{
    if constexpr (Source == TensorType::FP32)
        return static_cast<const float *>(a.embeddingSource)[size_t(token) * a.hidden + column];
    else if constexpr (Source == TensorType::FP16 || Source == TensorType::BF16)
    {
        const auto bits = static_cast<const std::uint16_t *>(a.embeddingSource)[size_t(token) * a.hidden + column];
        if constexpr (Source == TensorType::FP16)
            return __half2float(__ushort_as_half(bits));
        else
            return __uint_as_float(static_cast<unsigned>(bits) << 16);
    }
    else
        return llaminar2::native_embedding::decode<Source>(
            static_cast<const unsigned char *>(a.embeddingSource) + size_t(token) * a.packedLayout.row_stride_bytes,
            column, a.tables);
}

/** @brief Every thread owns one live embedding column and its HC repeats; column zero also publishes the row IDs. */
template<TensorType Source>
__global__ void publishDraftInputKernel(const __grid_constant__ CUDADSparkDraftInput a, size_t values)
{
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= values) return;
    const auto row = index / static_cast<unsigned>(a.hidden);
    const auto column = static_cast<unsigned>(index % static_cast<unsigned>(a.hidden));
    const auto &b = a.inputs;
    const unsigned req = static_cast<unsigned>(row) / static_cast<unsigned>(b.blockRows);
    const unsigned localRow = static_cast<unsigned>(row) % static_cast<unsigned>(b.blockRows);
    const int frontier = b.committedFrontier[req], anchor = b.anchor[req];
    if (frontier <= 0 || frontier > b.contextLimit - b.blockRows || anchor < 0 || anchor >= b.vocab) __trap();
    const int token = localRow == 0u ? anchor : b.noiseToken;
    const auto value = draftEmbeddingColumn<Source>(a, token, column);
    a.embedding[index] = value;
    for (int j = 0; j < a.hc; ++j) a.trunk[(row * a.hc + j) * a.hidden + column] = value;
    if (!column)
    {
        b.positions[row] = frontier + static_cast<int>(localRow);
        b.tokens[row] = token;
    }
}
} // namespace

/**
 * @brief Launch original-source quantized lookup without a replay-time converter.
 * @param source Original immutable table storage.
 * @param ids Device token source.
 * @param output Full-width FP32 destination.
 * @param rows Number of live rows represented by this captured executable.
 * @param width Original embedding width.
 * @param vocab Local original table row count.
 * @param offset Global first row of this vocabulary shard.
 * @param layout Exact source format/block/stride/extent identity.
 * @param tables Borrowed source IQ codebooks prepared before capture.
 * @param stream Exact non-null producer stream.
 * @return Backend status, rejecting null bindings and unsupported formats.
 */
extern "C" cudaError_t launch_embedding_lookup_native(
    const void *source, const int *ids, float *output, int rows, int width,
    int vocab, int offset, llaminar2::NativeEmbeddingLayout layout,
    llaminar2::NativeEmbeddingIQTables tables, cudaStream_t stream)
{
    if (!stream || !source || !ids || !output || rows <= 0 || width <= 0 || vocab <= 0 || offset < 0)
        return cudaErrorInvalidValue;
    return dispatchNativeSource(layout.source_type, [&]<llaminar2::TensorType Format>() {
        return launchNativeSource<Format>(source, ids, output, rows, width, vocab, offset, layout, tables, stream);
    });
}

/** @brief Launch original-source quantized lookup reading only `[0, *live_rows)` tokens. */
extern "C" cudaError_t launch_embedding_lookup_native_counted(
    const void *source, const int *ids, float *output, int capacity, const int *live_rows,
    int width, int vocab, int offset, llaminar2::NativeEmbeddingLayout layout,
    llaminar2::NativeEmbeddingIQTables tables, cudaStream_t stream)
{
    if (!stream || !source || !ids || !output || !live_rows || capacity <= 0 || width <= 0 || vocab <= 0 || offset < 0)
        return cudaErrorInvalidValue;
    return dispatchNativeSource(layout.source_type, [&]<llaminar2::TensorType Format>() {
        return launchNativeSourceCounted<Format>(source, ids, output, capacity, live_rows, width, vocab, offset, layout, tables, stream);
    });
}

/** @copydoc llaminar2::deepseek4::runCUDADSparkDraftInput */
void llaminar2::deepseek4::runCUDADSparkDraftInput(const CUDADSparkDraftInput &a, void *exactStream)
{
    const auto stream = static_cast<cudaStream_t>(exactStream);
    const auto &b = a.inputs;
    if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread ||
        b.blockRows <= 0 || b.requests <= 0 || b.contextLimit < b.blockRows || b.vocab <= 0 || b.noiseToken < 0 || b.noiseToken >= b.vocab ||
        !b.committedFrontier || !b.anchor || !b.positions || !b.tokens || b.positions == b.tokens ||
        b.positions == b.committedFrontier || b.positions == b.anchor || b.tokens == b.committedFrontier || b.tokens == b.anchor ||
        a.hidden <= 0 || a.hc <= 0 || !a.embeddingSource || !a.embedding || !a.trunk || a.embedding == a.trunk ||
        a.embeddingSource == a.embedding || a.embeddingSource == a.trunk)
        throw std::invalid_argument("DSpark draft input requires original source, exact stream and disjoint arena views");
    const auto values = size_t(b.requests) * size_t(b.blockRows) * size_t(a.hidden);
    constexpr unsigned threads = 256;
    const auto blocks = values / threads + (values % threads != 0u);
    if (values > std::numeric_limits<size_t>::max() / sizeof(float) / a.hc ||
        blocks > std::numeric_limits<int>::max())
        throw std::invalid_argument("DSpark draft input extent exceeds native indexing");
    const auto submit = [&]<TensorType Format>() -> cudaError_t {
        publishDraftInputKernel<Format><<<static_cast<unsigned>(blocks), threads, 0, stream>>>(a, values);
        return cudaGetLastError();
    };
    cudaError_t status;
    switch (a.sourceType)
    {
    case TensorType::FP32: status = submit.template operator()<TensorType::FP32>(); break;
    case TensorType::FP16: status = submit.template operator()<TensorType::FP16>(); break;
    case TensorType::BF16: status = submit.template operator()<TensorType::BF16>(); break;
    default:
        if (a.packedLayout.source_type != a.sourceType)
            throw std::invalid_argument("DSpark draft input lost the target's prepared source codebook");
        status = dispatchNativeSource(a.sourceType, [&]<TensorType Format>() {
            if (!validatesNativeSource<Format>(a.hidden, b.vocab, a.packedLayout, a.tables))
                return cudaErrorInvalidValue;
            return submit.template operator()<Format>();
        });
        break;
    }
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("DSpark CUDA draft input: ") + cudaGetErrorString(status));
}

#include "CUDANextNInput.inc"
