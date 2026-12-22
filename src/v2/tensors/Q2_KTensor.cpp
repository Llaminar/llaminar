/**
 * @file Q2_KTensor.cpp
 * @brief Q2_K quantized tensor implementation (2-bit K-quant, 256-element super-blocks)
 * @author David Sanftenberg
 * Aligned final storage keeps its original CPU allocator identity and lease;
 * row views inherit that endpoint without copying native blocks.
 */

#include "TensorClasses.h"
#include "../utils/OpenMPUtils.h"
#include "FP16Utils.h"

#include "VnniPackContext.h"
#include "../kernels/KernelFactory.h"
#include "SIMDHelpers.h"
#include <cstring>
#include <stdexcept>
#include "../utils/Logger.h"

#include <algorithm>
#include <cmath>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace llaminar2
{

    Q2_KTensor::Q2_KTensor(
        const std::vector<size_t> &shape,
        const std::vector<uint8_t> &raw_data)
        : Q2_KTensor(shape, AlignedVector<uint8_t>(raw_data))
    {
    }

    Q2_KTensor::Q2_KTensor(
        const std::vector<size_t> &shape,
        AlignedVector<uint8_t> raw_data, DeviceId device)
        : shape_(shape),
          is_view_(false),
          raw_data_(std::move(raw_data)),
          raw_data_ptr_(nullptr),
          view_byte_offset_(0),
          parent_(nullptr),
          device_(device),
          device_blocks_(nullptr)
    {
        if (!device.is_valid() || !device.is_cpu())
            throw std::invalid_argument("Q2_KTensor owned native storage requires its exact CPU allocator");
        if (shape.empty())
        {
            throw std::invalid_argument("Q2_KTensor: shape cannot be empty");
        }

        size_t n_elems = 1;
        for (auto dim : shape)
        {
            n_elems *= dim;
        }

        size_t n_blocks = (n_elems + Q2_KBlock::BLOCK_SIZE - 1) / Q2_KBlock::BLOCK_SIZE;
        size_t expected_bytes = n_blocks * sizeof(Q2_KBlock);

        if (raw_data_.size() < expected_bytes)
        {
            throw std::invalid_argument("Q2_KTensor: insufficient raw data");
        }
    }

    // Private view constructor
    Q2_KTensor::Q2_KTensor(const std::vector<size_t> &shape,
                           const uint8_t *parent_raw_data,
                           size_t byte_offset,
                           std::shared_ptr<TensorBase> parent)
        : shape_(shape),
          is_view_(true),
          raw_data_(),
          raw_data_ptr_(parent_raw_data),
          view_byte_offset_(byte_offset),
          parent_(parent),
          device_(parent ? parent->home_device() : DeviceId::cpu()),
          device_blocks_(nullptr)
    {
    }
    // Zero-copy constructor for mmap-backed data
    Q2_KTensor::Q2_KTensor(const std::vector<size_t> &shape,
                           const uint8_t *mmap_data,
                           size_t byte_size,
                           std::shared_ptr<void> mmap_lifetime_owner)
        : shape_(shape), is_view_(true), raw_data_(), raw_data_ptr_(mmap_data),
          view_byte_offset_(0), parent_(nullptr), mmap_owner_(std::move(mmap_lifetime_owner)),
          data_byte_size_(byte_size), device_(DeviceId::cpu()), device_blocks_(nullptr)
    {
        if (shape.empty())
        {
            throw std::invalid_argument("Q2_KTensor: shape cannot be empty");
        }

        size_t n_elems = 1;
        for (auto dim : shape)
        {
            n_elems *= dim;
        }

        size_t n_blocks = (n_elems + Q2_KBlock::BLOCK_SIZE - 1) / Q2_KBlock::BLOCK_SIZE;
        size_t expected_bytes = n_blocks * sizeof(Q2_KBlock);

        if (byte_size < expected_bytes)
        {
            throw std::invalid_argument("Q2_KTensor: insufficient mmap data (" +
                                        std::to_string(byte_size) + " bytes, expected " +
                                        std::to_string(expected_bytes) + ")");
        }
    }

    std::shared_ptr<TensorBase> Q2_KTensor::create_view(
        const std::vector<size_t> &new_shape,
        size_t offset)
    {
        if (new_shape.size() != 2)
        {
            throw std::invalid_argument("Q2_KTensor::create_view: only 2D views supported");
        }

        size_t K = 0;
        size_t total_rows = 0;
        if (shape_.size() == 2)
        {
            K = shape_[1];
            total_rows = shape_[0];
        }
        else if (shape_.size() == 3)
        {
            K = shape_[0];
            total_rows = shape_[1] * shape_[2];
        }
        else
        {
            throw std::invalid_argument("Q2_KTensor::create_view: parent must be 2D or 3D");
        }

        if (new_shape[1] != K)
        {
            throw std::invalid_argument("Q2_KTensor::create_view: K dimension must match parent");
        }
        if (offset % K != 0)
        {
            throw std::invalid_argument("Q2_KTensor::create_view: offset must be row-aligned");
        }
        const size_t first_row = offset / K;
        if (first_row + new_shape[0] > total_rows)
        {
            throw std::out_of_range("Q2_KTensor::create_view: view exceeds parent bounds");
        }

        const size_t blocks_per_row = (K + Q2_KBlock::BLOCK_SIZE - 1) / Q2_KBlock::BLOCK_SIZE;
        const size_t block_offset = first_row * blocks_per_row;
        const size_t byte_offset = block_offset * sizeof(Q2_KBlock);

        const uint8_t *root_data_ptr;
        size_t cumulative_byte_offset;
        std::shared_ptr<TensorBase> root_parent;

        if (is_view_)
        {
            root_data_ptr = raw_data_ptr_;
            cumulative_byte_offset = view_byte_offset_ + byte_offset;
            root_parent = parent_;
        }
        else
        {
            root_data_ptr = raw_data_.data();
            cumulative_byte_offset = byte_offset;
            root_parent = std::static_pointer_cast<TensorBase>(shared_from_this());
        }

        return std::shared_ptr<Q2_KTensor>(new Q2_KTensor(
            new_shape, root_data_ptr, cumulative_byte_offset, root_parent));
    }

    std::unique_ptr<ITensorGemm> Q2_KTensor::createGemm()
    {
        // Use centralized KernelFactory for device-aware dispatch
        auto dev_type = llaminar::v2::kernels::KernelFactory::getDeviceType(device_);
        return llaminar::v2::kernels::KernelFactory::createGemm(this, dev_type);
    }

    void Q2_KTensor::decodeBlockScalar(const Q2_KBlock &block, float *output)
    {
        // Q2_K: 256 elements in super-block
        // Layout matches llama.cpp: process in 2 chunks of 128 elements each
        // Each chunk has 4 groups of 32 elements with shared scale/min
        // Formula: d * scale * (int8_t)q2 - dmin * min

        const float d = fp16_to_fp32(block.d);
        const float dmin = fp16_to_fp32(block.dmin);

        const uint8_t *q = block.qs;
        float *y = output;

        int is = 0; // Scale index

        // Process 2 chunks of 128 elements each
        for (int n = 0; n < 256; n += 128)
        {
            int shift = 0;

            // 4 groups per chunk (4 * 32 = 128)
            for (int j = 0; j < 4; ++j)
            {
                // First group of 16 elements
                uint8_t sc = block.scales[is++];
                float dl = d * (sc & 0xF);
                float ml = dmin * (sc >> 4);
                for (int l = 0; l < 16; ++l)
                {
                    *y++ = dl * ((int8_t)((q[l] >> shift) & 3)) - ml;
                }

                // Second group of 16 elements
                sc = block.scales[is++];
                dl = d * (sc & 0xF);
                ml = dmin * (sc >> 4);
                for (int l = 0; l < 16; ++l)
                {
                    *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3)) - ml;
                }

                shift += 2;
            }
            q += 32;
        }
    }

#if defined(__AVX2__)
    void Q2_KTensor::decodeBlockAVX2(const Q2_KBlock &block, float *output)
    {
        // AVX2 implementation for Q2_K: 256 values with 2-bit precision
        const float d = fp16_to_fp32(block.d);
        const float dmin = fp16_to_fp32(block.dmin);

        const uint8_t *q = block.qs;
        float *y = output;

        int is = 0; // Scale index
        const __m256i mask3 = _mm256_set1_epi32(3);

        // Process 2 chunks of 128 elements each
        for (int n = 0; n < 256; n += 128)
        {
            // Load and expand 32 bytes of q once
            // 32 bytes -> 4 YMM registers of 32-bit ints
            __m128i q_bytes_0 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(q));      // 0..7
            __m128i q_bytes_1 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(q + 8));  // 8..15
            __m128i q_bytes_2 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(q + 16)); // 16..23
            __m128i q_bytes_3 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(q + 24)); // 24..31

            __m256i q_32_0 = _mm256_cvtepu8_epi32(q_bytes_0);
            __m256i q_32_1 = _mm256_cvtepu8_epi32(q_bytes_1);
            __m256i q_32_2 = _mm256_cvtepu8_epi32(q_bytes_2);
            __m256i q_32_3 = _mm256_cvtepu8_epi32(q_bytes_3);

            int shift = 0;

            // 4 groups per chunk (4 * 32 = 128)
            for (int j = 0; j < 4; ++j)
            {
                __m256i shift_vec = _mm256_set1_epi32(shift);

                // First group of 16 elements
                uint8_t sc = block.scales[is++];
                __m256 vdl = _mm256_set1_ps(d * (sc & 0xF));
                __m256 vml = _mm256_set1_ps(dmin * (sc >> 4));

                // 0..7
                __m256i q2_vals = _mm256_and_si256(_mm256_srlv_epi32(q_32_0, shift_vec), mask3);
                __m256 vq = _mm256_cvtepi32_ps(q2_vals);
                __m256 result = _mm256_sub_ps(_mm256_mul_ps(vdl, vq), vml);
                _mm256_storeu_ps(y, result);

                // 8..15
                q2_vals = _mm256_and_si256(_mm256_srlv_epi32(q_32_1, shift_vec), mask3);
                vq = _mm256_cvtepi32_ps(q2_vals);
                result = _mm256_sub_ps(_mm256_mul_ps(vdl, vq), vml);
                _mm256_storeu_ps(y + 8, result);

                y += 16;

                // Second group of 16 elements
                sc = block.scales[is++];
                vdl = _mm256_set1_ps(d * (sc & 0xF));
                vml = _mm256_set1_ps(dmin * (sc >> 4));

                // 16..23
                q2_vals = _mm256_and_si256(_mm256_srlv_epi32(q_32_2, shift_vec), mask3);
                vq = _mm256_cvtepi32_ps(q2_vals);
                result = _mm256_sub_ps(_mm256_mul_ps(vdl, vq), vml);
                _mm256_storeu_ps(y, result);

                // 24..31
                q2_vals = _mm256_and_si256(_mm256_srlv_epi32(q_32_3, shift_vec), mask3);
                vq = _mm256_cvtepi32_ps(q2_vals);
                result = _mm256_sub_ps(_mm256_mul_ps(vdl, vq), vml);
                _mm256_storeu_ps(y + 8, result);

                y += 16;
                shift += 2;
            }
            q += 32;
        }
    }
#endif

#if defined(__AVX512F__)
    void Q2_KTensor::decodeBlockAVX512(const Q2_KBlock &block, float *output)
    {
        // AVX512 implementation for Q2_K: 256 values with 2-bit precision
        const float d = fp16_to_fp32(block.d);
        const float dmin = fp16_to_fp32(block.dmin);

        const uint8_t *q = block.qs;
        float *y = output;

        int is = 0; // Scale index
        const __m512i mask3 = _mm512_set1_epi32(3);

        // Process 2 chunks of 128 elements each
        for (int n = 0; n < 256; n += 128)
        {
            // Load and expand 32 bytes of q once
            __m128i q_bytes_lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q));
            __m128i q_bytes_hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q + 16));

            __m512i q_32_lo = _mm512_cvtepu8_epi32(q_bytes_lo);
            __m512i q_32_hi = _mm512_cvtepu8_epi32(q_bytes_hi);

            int shift = 0;

            // 4 groups per chunk (4 * 32 = 128)
            for (int j = 0; j < 4; ++j)
            {
                __m512i shift_vec = _mm512_set1_epi32(shift);

                // First group of 16 elements - use AVX512 for full vectorization
                uint8_t sc = block.scales[is++];
                __m512 vdl = _mm512_set1_ps(d * (sc & 0xF));
                __m512 vml = _mm512_set1_ps(dmin * (sc >> 4));

                // Low 16
                __m512i q2_vals = _mm512_and_epi32(_mm512_srlv_epi32(q_32_lo, shift_vec), mask3);
                __m512 vq = _mm512_cvtepi32_ps(q2_vals);
                __m512 result = _mm512_sub_ps(_mm512_mul_ps(vdl, vq), vml);
                _mm512_storeu_ps(y, result);
                y += 16;

                // Second group of 16 elements
                sc = block.scales[is++];
                vdl = _mm512_set1_ps(d * (sc & 0xF));
                vml = _mm512_set1_ps(dmin * (sc >> 4));

                // High 16
                q2_vals = _mm512_and_epi32(_mm512_srlv_epi32(q_32_hi, shift_vec), mask3);
                vq = _mm512_cvtepi32_ps(q2_vals);
                result = _mm512_sub_ps(_mm512_mul_ps(vdl, vq), vml);
                _mm512_storeu_ps(y, result);
                y += 16;

                shift += 2;
            }
            q += 32;
        }
    }
#endif

    void Q2_KTensor::decodeBlock(const Q2_KBlock &block, float *output)
    {
#if defined(__AVX512F__)
        decodeBlockAVX512(block, output);
#elif defined(__AVX2__)
        decodeBlockAVX2(block, output);
#else
        decodeBlockScalar(block, output);
#endif
    }

    Q2_KTensor::~Q2_KTensor()
    {
        retireHostTransferLifetimeBeforeStorageDestruction();
        // Pre-destroy heap vectors to avoid glibc free(): invalid pointer crash
        // during implicit member destruction of large 3D MoE expert weight tensors.
        // See Q4_KTensor teardown investigation for details.
        { AlignedVector<uint8_t>().swap(raw_data_); }
        { std::vector<size_t>().swap(shape_); }
    }

    const float *Q2_KTensor::data() const
    {
        assertValid("Q2_KTensor::data");
        if (dequant_cache_.empty())
        {
            // Check if raw data was released after GEMM packing
            if (raw_data_released_)
            {
                LOG_DEBUG("Q2_KTensor::data() called but raw data was released after GEMM packing");
                return nullptr;
            }

            size_t total_elements = shape_[0] * shape_[1];
            dequant_cache_.resize(total_elements);
            const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
            const Q2_KBlock *blocks = reinterpret_cast<const Q2_KBlock *>(data_ptr);
            size_t blocks_per_row = (shape_[1] + Q2_KBlock::BLOCK_SIZE - 1) / Q2_KBlock::BLOCK_SIZE;
::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for schedule(static) if (total_elements > 10000)
            for (size_t r = 0; r < shape_[0]; ++r)
            {
                for (size_t b = 0; b < blocks_per_row; ++b)
                {
                    const size_t row_offset = r * shape_[1];
                    const size_t col_offset = b * Q2_KBlock::BLOCK_SIZE;
                    const size_t remaining = shape_[1] > col_offset ? (shape_[1] - col_offset) : 0;
                    const size_t valid_count = std::min(static_cast<size_t>(Q2_KBlock::BLOCK_SIZE), remaining);

                    if (valid_count == 0)
                    {
                        continue;
                    }

                    if (valid_count == Q2_KBlock::BLOCK_SIZE)
                    {
                        decodeBlock(blocks[r * blocks_per_row + b], &dequant_cache_[row_offset + col_offset]);
                    }
                    else
                    {
                        float temp[Q2_KBlock::BLOCK_SIZE];
                        decodeBlock(blocks[r * blocks_per_row + b], temp);
                        std::memcpy(&dequant_cache_[row_offset + col_offset], temp, valid_count * sizeof(float));
                    }
                }
            }
        }
        return dequant_cache_.data();
    }

    float *Q2_KTensor::mutable_data()
    {
        throw std::runtime_error("Q2_KTensor::mutable_data: quantized tensors are immutable");
    }

    void Q2_KTensor::decode_to_q8_0(size_t row_idx, size_t k_block_offset, Q8_0Block *output) const
    {
        if (output == nullptr)
        {
            throw std::invalid_argument("Q2_KTensor::decode_to_q8_0: output must not be null");
        }

        if (shape_.size() < 2)
        {
            throw std::runtime_error("Q2_KTensor::decode_to_q8_0: tensor shape is invalid");
        }

        if (row_idx >= shape_[0])
        {
            throw std::out_of_range("Q2_KTensor::decode_to_q8_0: row index out of bounds");
        }

        const size_t blocks_per_row = (shape_[1] + Q2_KBlock::BLOCK_SIZE - 1) / Q2_KBlock::BLOCK_SIZE;
        const size_t sub_blocks_per_super = Q2_KBlock::BLOCK_SIZE / Q8_0Block::BLOCK_SIZE; // 256 / 32 = 8
        const size_t total_q8_blocks = (shape_[1] + Q8_0Block::BLOCK_SIZE - 1) / Q8_0Block::BLOCK_SIZE;

        if (k_block_offset >= total_q8_blocks)
        {
            throw std::out_of_range("Q2_KTensor::decode_to_q8_0: block offset exceeds row length");
        }

        const size_t superblock_idx = k_block_offset / sub_blocks_per_super;
        const size_t subblock_idx = k_block_offset % sub_blocks_per_super;

        const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
        const Q2_KBlock *blocks = reinterpret_cast<const Q2_KBlock *>(data_ptr);
        const Q2_KBlock &block = blocks[row_idx * blocks_per_row + superblock_idx];

        simd::decode_q2_k_to_q8_0(block, subblock_idx, output->qs, &output->d);
    }

    bool Q2_KTensor::copyFrom(const TensorBase *src)
    {
        // Quantized tensors are read-only weights - no transfer needed
        (void)src;
        LOG_ERROR("[Q2_KTensor::copyFrom] Not implemented");
        return false;
    }

    // ===== Format Conversion Methods (TensorBase interface) =====

    void Q2_KTensor::to_bf16(uint16_t *dst) const
    {
        // Decode to FP32 first, then convert to BF16
        const size_t count = element_count();
        std::vector<float> temp_fp32(count);
        to_fp32(temp_fp32.data());

::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for
        for (size_t i = 0; i < count; ++i)
        {
            dst[i] = simd::fp32_to_bf16(temp_fp32[i]);
        }
    }

    void Q2_KTensor::to_fp16(uint16_t *dst) const
    {
        // Decode to FP32 first, then convert to FP16
        const size_t count = element_count();
        std::vector<float> temp_fp32(count);
        to_fp32(temp_fp32.data());

::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for
        for (size_t i = 0; i < count; ++i)
        {
            dst[i] = fp32_to_fp16(temp_fp32[i]);
        }
    }

    void Q2_KTensor::to_int8_blocked(int8_t *dst_int8, float *dst_scales, size_t block_size) const
    {
        // Decode to FP32 first, then quantize to int8
        const size_t total_elements = element_count();
        std::vector<float> temp_fp32(total_elements);
        to_fp32(temp_fp32.data());

        const size_t num_blocks = (total_elements + block_size - 1) / block_size;

::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for
        for (size_t block_idx = 0; block_idx < num_blocks; ++block_idx)
        {
            const size_t offset = block_idx * block_size;
            const size_t count = std::min(block_size, total_elements - offset);

            // Find max absolute value in block
            float max_abs = 0.0f;
            for (size_t i = 0; i < count; ++i)
            {
                max_abs = std::max(max_abs, std::abs(temp_fp32[offset + i]));
            }

            // Compute scale factor (avoid division by zero)
            const float scale = (max_abs > 1e-10f) ? (127.0f / max_abs) : 0.0f;
            dst_scales[block_idx] = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

            // Quantize block to int8 with rounding
            for (size_t i = 0; i < count; ++i)
            {
                const float val = temp_fp32[offset + i] * scale;
                const float clamped = std::max(-127.0f, std::min(127.0f, val));
                dst_int8[offset + i] = static_cast<int8_t>(std::round(clamped));
            }

            // Zero-fill partial block tail (if any)
            for (size_t i = count; i < block_size; ++i)
            {
                dst_int8[offset + i] = 0;
            }
        }
    }

    void Q2_KTensor::to_fp32_row(size_t row_idx, float *buffer) const
    {
        const auto &shp = shape();
        if (shp.size() != 2)
        {
            throw std::runtime_error("to_fp32_row() requires 2D tensor");
        }
        if (row_idx >= shp[0])
        {
            throw std::out_of_range("Row index out of bounds");
        }

        const size_t cols = shp[1];
        const size_t blocks_per_row = (cols + block_size() - 1) / block_size();

        for (size_t kb = 0; kb < blocks_per_row; ++kb)
        {
            const size_t offset = kb * block_size();
            const size_t count = std::min(block_size(), cols - offset);

            float temp[256]; // Max block size
            decode_block_at(row_idx, kb, temp);

            for (size_t i = 0; i < count; ++i)
            {
                buffer[offset + i] = temp[i];
            }
        }
    }

    void Q2_KTensor::to_fp32_span(size_t offset, size_t count, float *buffer) const
    {
        if (offset + count > element_count())
        {
            throw std::out_of_range("Span exceeds tensor bounds");
        }

        // Decode full tensor (inefficient but simple)
        std::vector<float> temp_fp32(element_count());
        to_fp32(temp_fp32.data());
        std::memcpy(buffer, temp_fp32.data() + offset, count * sizeof(float));
    }

    void Q2_KTensor::unpack_block_to_int8(
        size_t row_idx,
        size_t k_block_offset,
        int8_t *output) const
    {
        if (!output)
        {
            throw std::invalid_argument("Q2_KTensor::unpack_block_to_int8: output must not be null");
        }

        if (shape_.size() != 2)
        {
            throw std::runtime_error("Q2_KTensor::unpack_block_to_int8: tensor must be 2D");
        }

        if (row_idx >= shape_[0])
        {
            throw std::out_of_range("Q2_KTensor::unpack_block_to_int8: row index out of bounds");
        }

        // Map 32-element block index to 256-element super-block index
        size_t super_block_idx = k_block_offset / 8;
        size_t sub_block_idx = k_block_offset % 8;

        const size_t cols = shape_[1];
        const size_t super_blocks_per_row = (cols + Q2_KBlock::BLOCK_SIZE - 1) / Q2_KBlock::BLOCK_SIZE;

        if (super_block_idx >= super_blocks_per_row)
        {
            throw std::out_of_range("Q2_KTensor::unpack_block_to_int8: block offset out of bounds");
        }

        // Get Q2_K super-block
        const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
        const Q2_KBlock *blocks = reinterpret_cast<const Q2_KBlock *>(data_ptr);
        const Q2_KBlock &block = blocks[row_idx * super_blocks_per_row + super_block_idx];

        // Transcode directly to int8 (fused dequant/requant)
        float scale, min_val;
        simd::transcode_q2_k_to_int8(block, sub_block_idx, output, &scale, &min_val);
    }

    float Q2_KTensor::get_block_scale(
        size_t row_idx,
        size_t k_block_offset) const
    {
        if (shape_.size() != 2)
        {
            throw std::runtime_error("Q2_KTensor::get_block_scale: tensor must be 2D");
        }

        if (row_idx >= shape_[0])
        {
            throw std::out_of_range("Q2_KTensor::get_block_scale: row index out of bounds");
        }

        // Map 32-element block index to 256-element super-block index
        size_t super_block_idx = k_block_offset / 8;
        size_t sub_block_idx = k_block_offset % 8;

        const size_t cols = shape_[1];
        const size_t super_blocks_per_row = (cols + Q2_KBlock::BLOCK_SIZE - 1) / Q2_KBlock::BLOCK_SIZE;

        if (super_block_idx >= super_blocks_per_row)
        {
            throw std::out_of_range("Q2_KTensor::get_block_scale: block offset out of bounds");
        }

        // Get Q2_K super-block
        const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
        const Q2_KBlock *blocks = reinterpret_cast<const Q2_KBlock *>(data_ptr);
        const Q2_KBlock &block = blocks[row_idx * super_blocks_per_row + super_block_idx];

        // Transcode directly to int8 (fused dequant/requant)
        int8_t temp_i8[32];
        float scale, min_val;
        simd::transcode_q2_k_to_int8(block, sub_block_idx, temp_i8, &scale, &min_val);

        return scale;
    }

    float Q2_KTensor::get_block_min(
        size_t row_idx,
        size_t k_block_offset) const
    {
        if (shape_.size() != 2)
        {
            throw std::runtime_error("Q2_KTensor::get_block_min: tensor must be 2D");
        }

        if (row_idx >= shape_[0])
        {
            throw std::out_of_range("Q2_KTensor::get_block_min: row index out of bounds");
        }

        // Map 32-element block index to 256-element super-block index
        size_t super_block_idx = k_block_offset / 8;
        size_t sub_block_idx = k_block_offset % 8;

        const size_t cols = shape_[1];
        const size_t super_blocks_per_row = (cols + Q2_KBlock::BLOCK_SIZE - 1) / Q2_KBlock::BLOCK_SIZE;

        if (super_block_idx >= super_blocks_per_row)
        {
            throw std::out_of_range("Q2_KTensor::get_block_min: block offset out of bounds");
        }

        // Get Q2_K super-block
        const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
        const Q2_KBlock *blocks = reinterpret_cast<const Q2_KBlock *>(data_ptr);
        const Q2_KBlock &block = blocks[row_idx * super_blocks_per_row + super_block_idx];

        // Transcode directly to int8 (fused dequant/requant)
        int8_t temp_i8[32];
        float scale, min_val;
        simd::transcode_q2_k_to_int8(block, sub_block_idx, temp_i8, &scale, &min_val);

        return min_val;
    }

    void Q2_KTensor::unpack_superblock_to_int8(
        size_t row_idx,
        size_t superblock_idx,
        int8_t *output,
        float *scales,
        float *mins) const
    {
        if (!output)
        {
            throw std::invalid_argument("Q2_KTensor::unpack_superblock_to_int8: output must not be null");
        }

        if (shape_.size() != 2)
        {
            throw std::runtime_error("Q2_KTensor::unpack_superblock_to_int8: tensor must be 2D");
        }

        if (row_idx >= shape_[0])
        {
            throw std::out_of_range("Q2_KTensor::unpack_superblock_to_int8: row index out of bounds");
        }

        const size_t cols = shape_[1];
        const size_t super_blocks_per_row = (cols + Q2_KBlock::BLOCK_SIZE - 1) / Q2_KBlock::BLOCK_SIZE;

        if (superblock_idx >= super_blocks_per_row)
        {
            throw std::out_of_range("Q2_KTensor::unpack_superblock_to_int8: superblock index out of bounds");
        }

        // Get Q2_K super-block
        const uint8_t *data_ptr = is_view_ ? (raw_data_ptr_ + view_byte_offset_) : raw_data_.data();
        const Q2_KBlock *blocks = reinterpret_cast<const Q2_KBlock *>(data_ptr);
        const Q2_KBlock &block = blocks[row_idx * super_blocks_per_row + superblock_idx];

        // Unpack all 8 sub-blocks (256 elements total)
        simd::unpack_q2_k_superblock_to_int8(block, output, scales, mins);
    }

    void Q2_KTensor::packVnniBlock(const VnniPackContext &ctx, int source_n, int destination_n, int b) const
    {
        const size_t linear = vnniLinearIdx(ctx, destination_n, b);
        const int sb_per_row = vnniSuperBlocksPerRow(ctx.K);
        const int sb_idx = b / 8;
        const int sub_idx = b % 8;
        const auto *blk = &typed_data()[static_cast<size_t>(source_n) * sb_per_row + sb_idx];

        const int base_elem = sub_idx * 32;
        uint8_t raw2[32];
        for (int e = 0; e < 32; ++e)
        {
            const int i = base_elem + e;
            const int qs_byte = (i / 128) * 32 + (i % 32);
            const int shift = ((i % 128) / 32) * 2;
            raw2[e] = (blk->qs[qs_byte] >> shift) & 3;
        }

        uint8_t payload_buf[8];
        for (int half = 0; half < 2; ++half)
        {
            const int hbase = half * 16;
            for (int j = 0; j < 4; ++j)
            {
                payload_buf[half * 4 + j] = static_cast<uint8_t>(
                    raw2[hbase + j] |
                    (raw2[hbase + j + 4] << 2) |
                    (raw2[hbase + j + 8] << 4) |
                    (raw2[hbase + j + 12] << 6));
            }
        }

        std::memcpy(vnniPayloadDst(ctx, linear), payload_buf, 8);

        const int sc_lo_idx = sub_idx * 2;
        const int sc_hi_idx = sub_idx * 2 + 1;
        if (vnniCoded(ctx))
        {
            // Code: the two original scale/min bytes; d | dmin << 16 per superblock.
            vnniStoreCoded(ctx, linear, destination_n, b,
                           uint32_t{blk->scales[sc_lo_idx]} | (uint32_t{blk->scales[sc_hi_idx]} << 8),
                           uint32_t{blk->d} | (uint32_t{blk->dmin} << 16));
            return;
        }
        const float d_val = fp16_to_fp32(blk->d);
        const float dmin = fp16_to_fp32(blk->dmin);
        ctx.scales_array[linear] = fp32_to_fp16(d_val * static_cast<float>(blk->scales[sc_lo_idx] & 0xF));
        ctx.mins_array[linear] = fp32_to_fp16(d_val * static_cast<float>(blk->scales[sc_hi_idx] & 0xF));

        const uint16_t emb_min_lo = fp32_to_fp16(-dmin * static_cast<float>(blk->scales[sc_lo_idx] >> 4));
        const uint16_t emb_min_hi = fp32_to_fp16(-dmin * static_cast<float>(blk->scales[sc_hi_idx] >> 4));
        ctx.emins_array[linear] =
            static_cast<uint32_t>(emb_min_lo) | (static_cast<uint32_t>(emb_min_hi) << 16);
    }

} // namespace llaminar2
